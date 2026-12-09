#!/usr/bin/env python3
"""train.py — R6：双成员时间分片集成（AD-6；成员独立 seed/数据序）。

Phase A [0,150s)：成员A=8L/d512@drop0.25 短视界退火（EMA）；
Phase B [150,300s)：成员B=8L/d384@drop0.2（seed 43，独立采样流）。
predict_fn = 概率混合 p̄=(pA+pB)/2 的 log p̄（softmax(log p)=p；CE 口径正确）。
单成员/集成 val 双披露（EN-6）；headline = 集成 EMA 权重的 finalize。
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import prepare

OPT = {"lr": 3e-3, "betas": (0.9, 0.95), "weight_decay": 0.15,
       "grad_clip": 1.0, "warmup_steps": 80, "min_lr_frac": 0.005,
       "horizon_frac": 0.67}          # 各自 phase 内退火完成点
BATCH = 128
EVAL_EVERY = 100
EMA_DECAY = 0.997  # (fixed per-step lr)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def make_model(vocab_size, n_layer, n_head, n_embd, dropout):
    C = {"n_layer": n_layer, "n_head": n_head, "n_embd": n_embd,
         "block": prepare.BLOCK, "dropout": dropout}

    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            d, h = C["n_embd"], C["n_head"]
            self.h, self.hd = h, d // h
            self.qkv = nn.Linear(d, 3 * d, bias=False)
            self.proj = nn.Linear(d, d, bias=True)
            nn.init.zeros_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)
            self.drop = nn.Dropout(C["dropout"])

        def forward(self, x):
            B, T, Cc = x.shape
            q, k, v = self.qkv(x).split(Cc, dim=2)
            q = q.view(B, T, self.h, self.hd).transpose(1, 2)
            k = k.view(B, T, self.h, self.hd).transpose(1, 2)
            v = v.view(B, T, self.h, self.hd).transpose(1, 2)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            y = y.transpose(1, 2).contiguous().view(B, T, Cc)
            return self.drop(self.proj(y))

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            d = C["n_embd"]
            self.fc = nn.Linear(d, 4 * d)
            self.down = nn.Linear(4 * d, d)
            nn.init.zeros_(self.down.weight)
            nn.init.zeros_(self.down.bias)
            self.drop = nn.Dropout(C["dropout"])

        def forward(self, x):
            return self.drop(self.down(F.gelu(self.fc(x))))

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            d = C["n_embd"]
            self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.attn, self.mlp = Attn(), MLP()

        def forward(self, x):
            x = x + self.attn(self.ln1(x))
            return x + self.mlp(self.ln2(x))

    class GPT(nn.Module):
        def __init__(self):
            super().__init__()
            d = C["n_embd"]
            self.emb = nn.Embedding(vocab_size, d)
            self.pos = nn.Embedding(C["block"], d)
            self.blocks = nn.ModuleList([Block() for _ in range(C["n_layer"])])
            self.lnf = nn.LayerNorm(d)
            self.head = nn.Linear(d, vocab_size)
            self.drop = nn.Dropout(C["dropout"])
            for m in (self.emb, self.pos):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.head.bias)

        def forward(self, idx):
            T = idx.shape[1]
            x = self.emb(idx) + self.pos(torch.arange(T, device=idx.device))
            x = self.drop(x)
            for b in self.blocks:
                x = b(x)
            return self.head(self.lnf(x))

    return GPT()


def train_phase(model, opt, t0, t_end, ids_t, ar, n_tr, gen, vocab_size,
                lossfn, monitor, tag, log):
    plist = list(model.parameters())
    ema = [p.detach().clone() for p in plist]
    steps = 0
    horizon = (t_end - t0) * OPT["horizon_frac"]
    while time.time() - t0 < t_end - t0:
        el = time.time() - t0
        for _ in range(EVAL_EVERY):
            # 每步更新 lr（修复：原版只在块首更新导致 warmup 失效、退火分块）
            if steps < OPT["warmup_steps"]:
                lr = OPT["lr"] * (steps + 1) / OPT["warmup_steps"]
            else:
                f = min((time.time() - t0) / horizon, 1.0)
                lr = OPT["lr"] * (OPT["min_lr_frac"] + (1 - OPT["min_lr_frac"])
                                  * 0.5 * (1 + math.cos(math.pi * f)))
            for g in opt.param_groups:
                g["lr"] = lr
            offs = torch.randint(0, n_tr, (BATCH,), device=ids_t.device,
                                 generator=gen)
            buf = ids_t[offs.unsqueeze(1) + ar]
            xb, yb = buf[:, :-1], buf[:, 1:]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb)
                loss = lossfn(logits.reshape(-1, vocab_size).float(),
                              yb.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(plist, OPT["grad_clip"])
            opt.step()
            with torch.no_grad():
                for e, p in zip(ema, plist):
                    e.lerp_(p, 1 - EMA_DECAY)
            steps += 1
            if time.time() - t0 >= t_end - t0:
                break
        vl, vb = prepare.evaluate(monitor, ids_t.device)
        print(f"[{tag}] step {steps}: val_loss={vl:.4f} lr={lr:.2e} "
              f"({el:.1f}s)", flush=True)
        log.append((tag, steps, vl))
    with torch.no_grad():
        for p, e in zip(plist, ema):
            p.copy_(e)                      # EMA 权重作为成员终值
    vl, _ = prepare.evaluate(monitor, ids_t.device)
    print(f"[{tag}] EMA-end val_loss={vl:.4f}", flush=True)
    return vl


def main():
    torch.manual_seed(prepare.SEED)
    np.random.seed(prepare.SEED)
    device = torch.device("cuda")

    ids, vocab_size, tr, _, _ = prepare.load_all()
    ids_t = torch.from_numpy(ids.astype(np.int64)).to(device)
    ar = torch.arange(prepare.BLOCK + 1, device=device)
    n_tr = tr[1] - tr[0] - prepare.BLOCK - 1
    lossfn = nn.CrossEntropyLoss()
    T = prepare.TIME_BUDGET_SECONDS
    log = []

    # ---- Phase A：成员 A（seed 42）----
    genA = torch.Generator(device=device).manual_seed(prepare.SEED)
    mA = make_model(vocab_size, 8, 8, 512, 0.25).to(device)
    oA = torch.optim.AdamW(mA.parameters(), lr=OPT["lr"], betas=OPT["betas"],
                           weight_decay=OPT["weight_decay"], fused=True)
    t0 = time.time()
    vlA = train_phase(mA, oA, t0, t0 + T / 2, ids_t, ar, n_tr, genA,
                      vocab_size, lossfn, Wrap(mA), "A", log)

    # ---- Phase B：成员 B（seed 43，独立流）----
    torch.manual_seed(43)
    genB = torch.Generator(device=device).manual_seed(43)
    mB = make_model(vocab_size, 8, 8, 512, 0.25).to(device)
    oB = torch.optim.AdamW(mB.parameters(), lr=OPT["lr"], betas=OPT["betas"],
                           weight_decay=OPT["weight_decay"], fused=True)
    vlB = train_phase(mB, oB, t0 + T / 2, t0 + T, ids_t, ar, n_tr, genB,
                      vocab_size, lossfn, Wrap(mB), "B", log)

    print(json.dumps({"memberA_ema_val": round(vlA, 6),
                      "memberB_ema_val": round(vlB, 6)}), flush=True)

    def predict_fn(xb):                     # 概率混合；fp32 口径
        mA.eval(); mB.eval()
        with torch.no_grad():
            x = xb.to(device)
            la = torch.log_softmax(mA(x).float(), dim=-1)
            lb = torch.log_softmax(mB(x).float(), dim=-1)
            p = 0.5 * (la.exp() + lb.exp())
            out = torch.log(p + 1e-12)
        mA.train(); mB.train()
        return out

    prepare.finalize(predict_fn)


class Wrap(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, idx):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.m(idx)


if __name__ == "__main__":
    main()
