#!/usr/bin/env python3
"""train.py — agent 唯一可以修改的文件（模型 / 优化器 / 训练循环全在这里）。

任务：tinyshakespeare 字符级 LM。基线：nanogpt 式小 GPT。
约束（由 prepare.py 固定）：60s 墙钟预算；指标 = prepare.evaluate 的固定验证块 CE loss。

Exp1: 吞吐工程 — SDPA 因果注意力、GPU 常驻数据 + GPU 采样、
      tf32、极低评估频率、batch 64。模型/优化器超参与基线一致。
Exp2: + lr 调度 — 2s 线性 warmup + 时间基余弦退火到 0.1×peak@58s，peak 3e-3。（失败：不稳）
Exp3: 同调度，peak 降到 1.5e-3。（1.4882，最佳）
Exp4: 模型放大 6L/256d/8H（~4.7M 参数），其余同 Exp3。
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

CFG = {"n_layer": 6, "n_head": 8, "n_embd": 256, "block": prepare.BLOCK,
       "dropout": 0.0}
OPT = {"optimizer": "adamw", "lr": 1.5e-3, "weight_decay": 0.01,
       "betas": (0.9, 0.95), "grad_clip": 1.0,
       "warmup_s": 2.0, "min_lr_frac": 0.1}
BATCH_SIZE = 64

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        d = CFG["n_embd"]
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.ModuleDict({
            ("qkv", nn.Linear(d, 3 * d, bias=False)),
            ("proj", nn.Linear(d, d, bias=False)),
        })
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.attn["qkv"](self.ln1(x)).split(C, dim=2)
        # (B, T, C) -> (B, nh, T, hs)
        q = q.view(B, T, CFG["n_head"], -1).transpose(1, 2)
        k = k.view(B, T, CFG["n_head"], -1).transpose(1, 2)
        v = v.view(B, T, CFG["n_head"], -1).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=CFG["dropout"] if self.training else 0.0)
        a = a.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.attn["proj"](a)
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
        x = self.emb(idx) + self.pos.weight[:T][None]
        for b in self.blocks:
            x = b(x)
        return self.head(self.lnf(x))

# ============================ 固定流程：预算内训练 + 评估 ====================


def main():
    torch.manual_seed(prepare.SEED)
    np.random.seed(prepare.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ids_np, vocab_size, tr, _, _ = prepare.load_all()
    # GPU 常驻数据 + GPU 侧采样（一次索引即得 (B, block+1)）
    ids = torch.from_numpy(ids_np.astype(np.int64)).to(device)
    offs_lo, offs_hi = tr[0], tr[1] - prepare.BLOCK - 1
    ar = torch.arange(prepare.BLOCK + 1, device=device)
    g = torch.Generator(device=device)
    g.manual_seed(prepare.SEED)

    def get_batch():
        offs = torch.randint(offs_lo, offs_hi, (BATCH_SIZE,), device=device, generator=g)
        chunk = ids[offs[:, None] + ar]
        return chunk[:, :-1], chunk[:, 1:]

    model = GPT(vocab_size).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=OPT["lr"], betas=OPT["betas"],
                            weight_decay=OPT["weight_decay"])
    lossfn = nn.CrossEntropyLoss()

    t0, steps = time.time(), 0
    val_loss = bpb = float("nan")
    next_eval = 25.0
    warm, minf, peak = OPT["warmup_s"], OPT["min_lr_frac"], OPT["lr"]

    def set_lr(el):
        p = min(el / warm, 1.0) if warm > 0 else 1.0
        if el >= warm:
            c = min(max((el - warm) / (prepare.TIME_BUDGET_SECONDS - 1.0 - warm), 0.0), 1.0)
            p = minf + (1 - minf) * 0.5 * (1 + math.cos(math.pi * c))
        lr = peak * p
        for group in opt.param_groups:
            group["lr"] = lr
        return lr

    while True:
        for _ in range(20):
            set_lr(time.time() - t0)
            xb, yb = get_batch()
            logits = model(xb)
            loss = lossfn(logits.reshape(-1, vocab_size), yb.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if OPT["grad_clip"] > 0:
                torch.nn.utils.clip_grad_norm_(params, OPT["grad_clip"])
            opt.step()
            steps += 1
        el = time.time() - t0
        if el >= next_eval:
            val_loss, bpb = prepare.evaluate(model, device)
            print(f"step {steps}: val_loss={val_loss:.4f} bpb={bpb:.4f} "
                  f"({el:.1f}s)", flush=True)
            next_eval = el + 25.0
        if el >= prepare.TIME_BUDGET_SECONDS - 1.0:
            break

    val_loss, bpb = prepare.evaluate(model, device)
    print(f"FINAL step {steps}: val_loss={val_loss:.4f} bpb={bpb:.4f} "
          f"({time.time() - t0:.1f}s)", flush=True)
    print(json.dumps({"val_loss": round(val_loss, 6), "bpb": round(bpb, 4),
                      "steps": steps,
                      "seconds": round(time.time() - t0, 1), "device": str(device)}))


if __name__ == "__main__":
    main()
