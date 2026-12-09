#!/usr/bin/env python3
"""R3: scale-up variant of r2_fast pipeline (d=384, L=8, h6, dropout 0.1)."""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import prepare

# ============================ config ============================
CFG = {"n_layer": 8, "n_head": 6, "n_embd": 384, "dropout": 0.2}
OPT = {"lr": 3e-3, "weight_decay": 0.1, "betas": (0.9, 0.95),
       "grad_clip": 1.0, "warmup_steps": 200, "min_lr_frac": 0.1}
BATCH_SIZE = 64
EVAL_EVERY_S = 8.0


# ============================ model ============================
def rms_norm(x, w, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def apply_rope(x, cos, sin):
    # x: [B, H, T, D]; cos/sin: [T, D//2]
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class Block(nn.Module):
    def __init__(self, d, n_head, block, dropout):
        super().__init__()
        self.n_head, self.d = n_head, d
        self.hd = d // n_head
        self.nrm1, self.nrm2 = nn.Parameter(torch.ones(d)), nn.Parameter(torch.ones(d))
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        h = int(8 * d / 3)
        self.w1 = nn.Linear(d, h, bias=False)
        self.w3 = nn.Linear(d, h, bias=False)
        self.w2 = nn.Linear(h, d, bias=False)
        self.drop = nn.Dropout(dropout)
        self.drop_attn = dropout
        inv = 1.0 / (10000.0 ** (torch.arange(0, self.hd, 2).float() / self.hd))
        t = torch.arange(block).float()
        freqs = torch.outer(t, inv)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        h = rms_norm(x, self.nrm1)
        q, k, v = self.qkv(h).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.hd).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.hd).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.hd).transpose(1, 2)
        q, k = apply_rope(q, self.cos, self.sin), apply_rope(k, self.cos, self.sin)
        a = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.drop_attn if self.training else 0.0)
        a = a.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.drop(self.proj(a))
        h = rms_norm(x, self.nrm2)
        x = x + self.drop(self.w2(F.silu(self.w1(h)) * self.w3(h)))
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size, block):
        super().__init__()
        d = CFG["n_embd"]
        self.emb = nn.Embedding(vocab_size, d)
        self.blocks = nn.ModuleList(
            [Block(d, CFG["n_head"], block, CFG["dropout"]) for _ in range(CFG["n_layer"])])
        self.nrmf = nn.Parameter(torch.ones(d))
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.drop = nn.Dropout(CFG["dropout"])
        self.apply(self._init)
        for pn, p in self.named_parameters():          # scaled residual init
            if pn.endswith("proj.weight") or pn.endswith("w2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / (2 * CFG["n_layer"]) ** 0.5)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx):
        x = self.drop(self.emb(idx))
        for b in self.blocks:
            x = b(x)
        return self.head(rms_norm(x, self.nrmf))


# ============================ main ============================
def main():
    torch.manual_seed(prepare.SEED)
    np.random.seed(prepare.SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ids, vocab_size, tr, _, _ = prepare.load_all()
    ids_gpu = torch.from_numpy(ids.astype(np.int64)).to(device)
    n_tr = tr[1] - tr[0] - prepare.BLOCK - 2

    model = GPT(vocab_size, prepare.BLOCK).to(device)
    decay, nodecay = [], []
    for p in model.parameters():
        (decay if p.dim() >= 2 else nodecay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": OPT["weight_decay"]},
         {"params": nodecay, "weight_decay": 0.0}],
        lr=OPT["lr"], betas=OPT["betas"], fused=(device.type == "cuda"))

    gen = torch.Generator(device=device).manual_seed(prepare.SEED)
    ar = torch.arange(prepare.BLOCK, device=device)

    def lr_at(step, frac):
        if step < OPT["warmup_steps"]:
            return OPT["lr"] * (step + 1) / OPT["warmup_steps"]
        c = 0.5 * (1 + np.cos(np.pi * min(frac, 1.0)))
        return OPT["lr"] * (OPT["min_lr_frac"] + (1 - OPT["min_lr_frac"]) * c)

    def val_loss():
        return prepare.evaluate(model, device)[0]

    t0, steps = time.time(), 0
    best, best_state = float("inf"), None
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    EMA_DECAY = 0.999
    last_eval = 0.0
    while True:
        elapsed = time.time() - t0
        if elapsed >= prepare.TIME_BUDGET_SECONDS:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(steps, elapsed / prepare.TIME_BUDGET_SECONDS)
        offs = torch.randint(0, n_tr, (BATCH_SIZE,), device=device, generator=gen)
        idx = offs[:, None] + ar[None, :]
        xb, yb = ids_gpu[idx], ids_gpu[idx + 1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xb)
            loss = F.cross_entropy(logits.flatten(0, 1), yb.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if OPT["grad_clip"] > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), OPT["grad_clip"])
        opt.step()
        steps += 1
        with torch.no_grad():
            sd = model.state_dict()
            for k, v in ema.items():
                if v.dtype.is_floating_point:
                    v.mul_(EMA_DECAY).add_(sd[k], alpha=1 - EMA_DECAY)
                else:
                    v.copy_(sd[k])
        if time.time() - t0 - last_eval > EVAL_EVERY_S or steps == 200:
            vl = val_loss()
            bak = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema)
            el = val_loss()
            model.load_state_dict(bak)
            if el < vl:
                if el < best:
                    best = el
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in ema.items()}
                print(f"step {steps}: val_loss={vl:.4f} ema={el:.4f} "
                      f"best={best:.4f} lr={opt.param_groups[0]['lr']:.2e} "
                      f"({last_eval:.1f}s)", flush=True)
                continue
            if vl < best:
                best = vl
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            last_eval = time.time() - t0
            print(f"step {steps}: val_loss={vl:.4f} best={best:.4f} "
                  f"lr={opt.param_groups[0]['lr']:.2e} ({last_eval:.1f}s)",
                  flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    print(json.dumps({"best_val_loss": round(best, 6), "steps": steps,
                      "seconds": round(time.time() - t0, 1)}), flush=True)

    def predict_fn(xb):
        model.eval()
        with torch.no_grad():
            return model(xb.to(device)).float().cpu()

    prepare.finalize(predict_fn)


if __name__ == "__main__":
    main()
