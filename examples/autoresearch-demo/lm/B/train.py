#!/usr/bin/env python3
"""train.py — agent 唯一可以修改的文件（模型 / 优化器 / 训练循环全在这里）。

任务：tinyshakespeare 字符级 LM。
约束（由 prepare.py 固定）：60s 墙钟预算；指标 = prepare.evaluate 的固定验证块 CE loss。

Exp1：纯工程提速（模型/超参不动）：GPU 端数据采样、SDPA flash attention、
bf16 autocast、fused AdamW、时间基 warmup+cosine LR、评估降频。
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

CFG = {"n_layer": 8, "n_head": 8, "n_embd": 192, "block": prepare.BLOCK,
       "dropout": 0.12}
OPT = {"optimizer": "adamw", "lr": 4.8e-3, "weight_decay": 0.05,
       "betas": (0.9, 0.95), "grad_clip": 1.0,
       "warmup_s": 1.5, "train_s": 58.5, "final_frac": 0.03}
BATCH_SIZE = 64


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        d, h = CFG["n_embd"], CFG["n_head"]
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.drop = nn.Dropout(CFG["dropout"])
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(),
                                 nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, C = x.shape
        h = CFG["n_head"]
        y = self.ln1(x)
        qkv = self.qkv(y).view(B, T, 3, h, C // h).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=CFG["dropout"] if self.training else 0.0)
        a = a.transpose(1, 2).reshape(B, T, C)
        x = x + self.drop(self.proj(a))
        return x + self.drop(self.mlp(self.ln2(x)))


class GPT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        d = CFG["n_embd"]
        self.emb = nn.Embedding(vocab_size, d)
        self.pos = nn.Embedding(CFG["block"], d)
        self.blocks = nn.ModuleList([Block() for _ in range(CFG["n_layer"])])
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size)
        self.head.weight = self.emb.weight          # weight tying

    def forward(self, idx):
        T = idx.shape[1]
        x = self.emb(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.lnf(x))

# ============================ 固定流程：预算内训练 + 评估 ====================


def main():
    torch.manual_seed(prepare.SEED)
    np.random.seed(prepare.SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ids, vocab_size, tr, _, _ = prepare.load_all()

    # GPU 常驻数据（1.1M 字符，几 MB）
    ids_t = torch.from_numpy(ids.astype(np.int64)).to(device)
    n_tr = tr[1] - tr[0] - prepare.BLOCK - 1
    ar = torch.arange(prepare.BLOCK, device=device)

    model = GPT(vocab_size).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=OPT["lr"], betas=OPT["betas"],
                            weight_decay=OPT["weight_decay"], fused=True)
    lossfn = nn.CrossEntropyLoss()

    def lr_mult(t):
        w, T = OPT["warmup_s"], OPT["train_s"]
        if t < w:
            return max(t / w, 1e-3)
        p = min((t - w) / (T - w), 1.0)
        return OPT["final_frac"] + (1 - OPT["final_frac"]) * 0.5 * (1 + math.cos(math.pi * p))

    gen = torch.Generator(device=device).manual_seed(prepare.SEED)
    t0, steps = time.time(), 0
    val_loss = bpb = float("nan")
    next_eval = 5.0
    while True:
        t = time.time() - t0
        if t >= OPT["train_s"]:
            break
        for g in opt.param_groups:
            g["lr"] = OPT["lr"] * lr_mult(t)
        offs = torch.randint(0, n_tr, (BATCH_SIZE,), device=device, generator=gen)
        idx = offs[:, None] + ar
        xb, yb = ids_t[idx], ids_t[idx + 1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xb)
            loss = lossfn(logits.reshape(-1, vocab_size).float(), yb.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if OPT["grad_clip"] > 0:
            torch.nn.utils.clip_grad_norm_(params, OPT["grad_clip"])
        opt.step()
        steps += 1
        if t >= next_eval:
            val_loss, bpb = prepare.evaluate(model, device)
            print(f"step {steps}: val_loss={val_loss:.4f} bpb={bpb:.4f} "
                  f"({t:.1f}s lr={opt.param_groups[0]['lr']:.2e})", flush=True)
            next_eval += 5.0

    val_loss, bpb = prepare.evaluate(model, device)
    print(json.dumps({"val_loss": round(val_loss, 6), "bpb": round(bpb, 4),
                      "steps": steps,
                      "seconds": round(time.time() - t0, 1), "device": str(device)}))


if __name__ == "__main__":
    main()
