#!/usr/bin/env python3
"""train.py — v2 快速实现（agent 可修改文件）。

相对基线的改动（fast-dl-training §3 杠杆）：
  - 数据全 GPU 常驻 + 设备端采样（消除每步 CPU 切片与 H2D，§3 数据管道）
  - F.scaled_dot_product_attention(is_causal=True) 替代 nn.MultiheadAttention
  - bf16 autocast + fp32 主权重（质量对照见台账）
  - fused AdamW（支持矩阵已验证：torch 2.10.0+cu128 / CUDA OK）
  - 时间基 warmup + 余弦衰减；损失窗口化同步，稀疏日志（§2 减 D2H）
  - tied embedding/head；2D 权重 wd=0.1，emb/1D wd=0
指标口径不变：prepare 固定 128 验证块 CE（finalize 统一收尾）。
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

# ============================ 可调区 ============================
CFG = {"n_layer": 6, "n_head": 8, "n_embd": 512, "block": prepare.BLOCK,
       "dropout": 0.1}
OPT = {"lr": 1.5e-3, "betas": (0.9, 0.95), "wd_matrix": 0.1, "grad_clip": 1.0,
       "warmup_s": 5.0, "min_lr_frac": 0.25}
BATCH = 64
LOG_EVERY = 250
VAL_EVERY = 200
K = 6


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        d, H = CFG["n_embd"], CFG["n_head"]
        assert d % H == 0
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 4 * d, bias=False)
        self.fc2 = nn.Linear(4 * d, d, bias=False)
        self.H = H

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=2)
        hd = C // self.H
        q = q.view(B, T, self.H, hd).transpose(1, 2)
        k = k.view(B, T, self.H, hd).transpose(1, 2)
        v = v.view(B, T, self.H, hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=CFG["dropout"] if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(y)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x)), approximate="tanh"))
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        d = CFG["n_embd"]
        self.emb = nn.Embedding(vocab_size, d)
        self.pos = nn.Embedding(CFG["block"], d)
        self.blocks = nn.ModuleList([Block() for _ in range(CFG["n_layer"])])
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.head.weight = self.emb.weight          # tying
        self.apply(self._init)
        # 残差出口按深度缩放（GPT-2 风格）
        for b in self.blocks:
            nn.init.normal_(b.proj.weight, std=0.02 / math.sqrt(2 * CFG["n_layer"]))
            nn.init.normal_(b.fc2.weight, std=0.02 / math.sqrt(2 * CFG["n_layer"]))

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def reinit(self):
        self.apply(self._init)
        for b in self.blocks:
            nn.init.normal_(b.proj.weight, std=0.02 / math.sqrt(2 * CFG["n_layer"]))
            nn.init.normal_(b.fc2.weight, std=0.02 / math.sqrt(2 * CFG["n_layer"]))
        self.head.weight = self.emb.weight

    def forward(self, idx):
        T = idx.shape[1]
        x = self.emb(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.lnf(x))


# ============================ 训练流程 ============================

def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    ids, vocab_size, tr, _, _ = prepare.load_all()
    BLK = prepare.BLOCK
    ids_t = torch.from_numpy(ids.astype(np.int64)).to(device)
    n_tr = tr[1] - tr[0] - BLK - 1
    ar = torch.arange(BLK, device=device)
    Xva = torch.from_numpy(prepare.eval_blocks("va")[0].astype(np.int64)).to(device)
    Yva = torch.from_numpy(prepare.eval_blocks("va")[1].astype(np.int64)).to(device)

    budget = prepare.TIME_BUDGET_SECONDS
    wall0 = time.time()
    kept, ens_val_best = [], float("inf")
    slot = (budget - 8.0) / K              # 含成员间评估开销的绝对时间片
    members = []                            # 各成员 best state_dict

    model = GPT(vocab_size).to(device)
    train_fn = torch.compile(model)

    def build(seed):
        torch.manual_seed(seed)
        model.reinit()

    def build_opt():
        decay, no_decay = [], []
        for n_, p in model.named_parameters():
            if p.ndim >= 2 and "emb" not in n_:
                decay.append(p)
            else:
                no_decay.append(p)
        try:
            o = torch.optim.AdamW([{"params": decay, "weight_decay": OPT["wd_matrix"]},
                                   {"params": no_decay, "weight_decay": 0.0}],
                                  lr=OPT["lr"], betas=OPT["betas"],
                                  fused=(device.type == "cuda"))
        except Exception as e:
            print(f"[warn] fused AdamW unavailable ({e})", flush=True)
            o = torch.optim.AdamW([{"params": decay, "weight_decay": OPT["wd_matrix"]},
                                   {"params": no_decay, "weight_decay": 0.0}],
                                  lr=OPT["lr"], betas=OPT["betas"])
        return o

    @torch.no_grad()
    def val_of(m):
        m.eval()
        tot, n = 0.0, 0
        for i in range(0, Xva.shape[0], 128):
            logits = m(Xva[i:i + 128])
            tot += float(F.cross_entropy(logits.view(-1, vocab_size),
                                         Yva[i:i + 128].view(-1), reduction="sum"))
            n += Xva[i:i + 128].numel()
        m.train()
        return tot / n

    @torch.no_grad()
    def ensemble_val(states):
        m = model
        tot, n = 0.0, 0
        m.eval()
        for i in range(0, Xva.shape[0], 64):
            acc = None
            for sd in states:
                m.load_state_dict(sd)
                lg = m(Xva[i:i + 64])
                acc = lg if acc is None else acc + lg
            acc = acc / len(states)
            tot += float(F.cross_entropy(acc.view(-1, vocab_size),
                                         Yva[i:i + 64].view(-1), reduction="sum"))
            n += Xva[i:i + 64].numel()
        model.train()
        return tot / n

    DROP_CYC = [0.10, 0.15, 0.20]
    LR_JIT = [1.0, 0.85, 1.15, 0.92, 1.08, 1.0]
    for k in range(K):
        CFG["dropout"] = DROP_CYC[k % len(DROP_CYC)]
        build(prepare.SEED + 1000 * k)
        opt = build_opt()
        peak = OPT["lr"] * LR_JIT[k % len(LR_JIT)]
        warm = OPT["warmup_s"]

        def lr_at(el, peak=peak, warm=warm):
            if el < warm:
                return peak * el / warm
            p = min(1.0, (el - warm) / max(1e-9, slot - warm))
            return peak * (OPT["min_lr_frac"] + (1 - OPT["min_lr_frac"])
                           * 0.5 * (1 + math.cos(math.pi * p)))

        t0, step = time.time(), 0
        t_end = wall0 + (k + 1) * slot       # 绝对截止（评估开销计入片内）
        best_val, best_state = float("inf"), None
        while True:
            el = time.time() - t0
            if time.time() >= t_end:
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(el)
            ix = torch.randint(0, n_tr, (BATCH,), device=device)
            xb = ids_t[ix[:, None] + ar[None, :]]
            yb = ids_t[ix[:, None] + ar[None, :] + 1]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = train_fn(xb)
                loss = F.cross_entropy(logits.view(-1, vocab_size), yb.view(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), OPT["grad_clip"])
            opt.step()
            step += 1
            if step % VAL_EVERY == 0:
                v = val_of(model)
                if v < best_val:
                    best_val = v
                    best_state = {kk: t.detach().clone()
                                  for kk, t in model.state_dict().items()}
                print(f"  [m{k}] step {step} val={v:.4f} best={best_val:.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        if best_state is None:               # 防御：成员太短没赶上评估点
            best_val = val_of(model)
            best_state = {kk: t.detach().clone()
                          for kk, t in model.state_dict().items()}
        cand = kept + [best_state]
        ev = ensemble_val(cand)
        if not kept or ev < ens_val_best:
            kept, ens_val_best = cand, ev
            tag = "kept"
        else:
            tag = "dropped"
        print(f"[m{k}] done: best_single={best_val:.4f} steps={step} "
              f"ens({len(kept)})={ev:.4f}[{tag}] wall={time.time() - wall0:.0f}s", flush=True)
    members = kept

    ens_val = ens_val_best
    print(json.dumps({"val_loss": round(ens_val, 6), "kind": "ensemble",
                      "n_members": len(members),
                      "seconds": round(time.time() - wall0, 1)}), flush=True)

    # ---- 收尾契约（v2.1）----
    eval_model = model
    eval_model.eval()

    def predict_fn(xb):
        with torch.no_grad():
            xb = xb.to(device)
            acc = None
            for sd in members:
                eval_model.load_state_dict(sd)
                lg = eval_model(xb)
                acc = lg if acc is None else acc + lg
            return acc / len(members)

    prepare.finalize(predict_fn)


if __name__ == "__main__":
    main()
