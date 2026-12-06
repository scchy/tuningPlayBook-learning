#!/usr/bin/env python3
"""train.py — agent 唯一可以修改的文件（模型 / 优化器 / 训练循环全在这里）。

任务：tinyshakespeare 字符级 LM。约束（由 prepare.py 固定）：300s 墙钟预算；
指标 = prepare.evaluate 的固定验证块 CE loss。

Exp2（SU-1 复用已验证配方 + 过拟合诊断响应）：采用 nanoGPT shakespeare_char 预设
（6L/384d/6h，dropout 0.2）+ 时间基 warmup+cosine lr 计划（让预算末点成为最优点，AN-4）。
复合改动（AD-5）变量清单与预期方向：
  1. 模型规模 4L/128d → 6L/384d（吸收闲置算力，预期 val↓）
  2. dropout 0 → 0.2（curve_diagnosis：病态过拟合 → 加正则）
  3. lr 恒定 1e-3 → warmup 3% + cosine 衰减至 10%（末值≈最优值）
  4. AdamW 参数组：仅 dim>=2 权重 decay，wd 0.01→0.1；fused 加速
回滚点：snapshots/train_exp1.py
口径（EN-6）：末行 val_loss = 预算末值；best_val_loss 双数披露。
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

# ============================ 可调区：模型与优化（agent 修改这里） ============

CFG = {"n_layer": 6, "n_head": 6, "n_embd": 384, "block": prepare.BLOCK,
       "dropout": 0.2}
OPT = {"optimizer": "adamw", "lr": 1e-3, "weight_decay": 0.1,
       "betas": (0.9, 0.95), "grad_clip": 1.0}
BATCH_SIZE = 64
USE_BF16 = True
EVAL_EVERY = 50
WARMUP_FRAC = 0.03          # 墙钟时间占比
LR_DECAY_FRAC = 0.1         # cosine 末端保留峰值比例


class CausalSelfAttention(nn.Module):
    def __init__(self, d, n_head, dropout):
        super().__init__()
        self.n_head = n_head
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.dropout = dropout

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        d = CFG["n_embd"]
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = CausalSelfAttention(d, CFG["n_head"], CFG["dropout"])
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        d = CFG["n_embd"]
        self.emb = nn.Embedding(vocab_size, d)
        self.pos = nn.Embedding(CFG["block"], d)
        self.blocks = nn.ModuleList([Block() for _ in range(CFG["n_layer"])])
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size)

    def forward(self, idx):
        T = idx.shape[1]
        x = self.emb(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.lnf(x))

# ============================ 固定流程：预算内训练 + 评估 ====================


def lr_at(p):
    """墙钟进度 p∈[0,1] → lr（warmup 3% + cosine 至 10% 峰值）。"""
    if p < WARMUP_FRAC:
        return OPT["lr"] * p / WARMUP_FRAC
    w = (p - WARMUP_FRAC) / (1.0 - WARMUP_FRAC)
    return OPT["lr"] * (LR_DECAY_FRAC + (1 - LR_DECAY_FRAC)
                        * 0.5 * (1 + math.cos(math.pi * w)))


def main():
    torch.manual_seed(prepare.SEED)
    np.random.seed(prepare.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ids, vocab_size, tr, _, _ = prepare.load_all()
    tr_data = torch.from_numpy(
        ids[tr[0]:tr[1]].astype(np.int64)).to(device)
    n_tr = tr_data.numel() - prepare.BLOCK - 1
    ar = torch.arange(prepare.BLOCK + 1, device=device)
    gen = torch.Generator(device=device)
    gen.manual_seed(prepare.SEED)

    model = GPT(vocab_size).to(device)
    decay_p = [p for p in model.parameters() if p.dim() >= 2]
    nodecay_p = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay_p, "weight_decay": OPT["weight_decay"]},
              {"params": nodecay_p, "weight_decay": 0.0}]
    try:
        opt = torch.optim.AdamW(groups, lr=OPT["lr"], betas=OPT["betas"],
                                fused=True)
    except (RuntimeError, TypeError):
        opt = torch.optim.AdamW(groups, lr=OPT["lr"], betas=OPT["betas"])
    lossfn = nn.CrossEntropyLoss()

    t0, steps = time.time(), 0
    val_loss = bpb = float("nan")
    best_val = float("inf")
    train_loss_avg = float("nan")
    budget = prepare.TIME_BUDGET_SECONDS
    while time.time() - t0 < budget:
        tsum, tn = 0.0, 0
        for _ in range(EVAL_EVERY):
            lr = lr_at((time.time() - t0) / budget)
            for g in opt.param_groups:
                g["lr"] = lr
            ix = torch.randint(n_tr, (BATCH_SIZE,), device=device, generator=gen)
            chunk = tr_data[ix[:, None] + ar[None, :]]
            xb, yb = chunk[:, :-1], chunk[:, 1:]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_BF16):
                logits = model(xb)
                loss = lossfn(logits.reshape(-1, vocab_size).float(),
                              yb.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if OPT["grad_clip"] > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), OPT["grad_clip"])
            opt.step()
            tsum += float(loss)
            tn += 1
            steps += 1
        train_loss_avg = tsum / tn
        val_loss, bpb = prepare.evaluate(model, device)
        best_val = min(best_val, val_loss)
        print(f"step {steps}: train={train_loss_avg:.4f} val_loss={val_loss:.4f} "
              f"bpb={bpb:.4f} lr={lr:.2e} ({time.time() - t0:.1f}s)", flush=True)

    print(json.dumps({"val_loss": round(val_loss, 6), "bpb": round(bpb, 4),
                      "best_val_loss": round(best_val, 6),
                      "steps": steps, "train_loss_last": round(train_loss_avg, 4),
                      "seconds": round(time.time() - t0, 1), "device": str(device)}))


if __name__ == "__main__":
    main()
