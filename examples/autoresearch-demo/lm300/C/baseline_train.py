#!/usr/bin/env python3
"""train.py — agent 唯一可以修改的文件（模型 / 优化器 / 训练循环全在这里）。

任务：tinyshakespeare 字符级 LM。基线：nanogpt 式小 GPT。
约束（由 prepare.py 固定）：60s 墙钟预算；指标 = prepare.evaluate 的固定验证块 CE loss。
"""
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

# ============================ 可调区：模型与优化（agent 修改这里） ============

CFG = {"n_layer": 4, "n_head": 4, "n_embd": 128, "block": prepare.BLOCK,
       "dropout": 0.0}
OPT = {"optimizer": "adamw", "lr": 1e-3, "weight_decay": 0.01,
       "betas": (0.9, 0.95), "grad_clip": 1.0}
BATCH_SIZE = 32


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        d = CFG["n_embd"]
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, CFG["n_head"], dropout=CFG["dropout"],
                                          batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, mask):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + a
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
        mask = torch.triu(torch.full((T, T), float("-inf"),
                                     device=idx.device), diagonal=1)
        for b in self.blocks:
            x = b(x, mask)
        return self.head(self.lnf(x))

# ============================ 固定流程：预算内训练 + 评估 ====================


def main():
    torch.manual_seed(prepare.SEED)
    np.random.seed(prepare.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ids, vocab_size, tr, _, _ = prepare.load_all()
    Xva = torch.from_numpy(prepare.eval_blocks("va")[0].astype(np.int64)).to(device)

    model = GPT(vocab_size).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=OPT["lr"], betas=OPT["betas"],
                            weight_decay=OPT["weight_decay"])
    lossfn = nn.CrossEntropyLoss()

    rng = np.random.RandomState(prepare.SEED)
    n_tr = tr[1] - tr[0] - prepare.BLOCK - 1
    t0, steps = time.time(), 0
    val_loss = bpb = float("nan")
    while time.time() - t0 < prepare.TIME_BUDGET_SECONDS:
        for _ in range(25):                      # 每 25 步查一次表
            offs = tr[0] + rng.randint(n_tr, size=BATCH_SIZE)
            xb = torch.from_numpy(np.stack(
                [ids[o:o + prepare.BLOCK] for o in offs]).astype(np.int64)).to(device)
            yb = torch.from_numpy(np.stack(
                [ids[o + 1:o + 1 + prepare.BLOCK] for o in offs]).astype(np.int64)).to(device)
            logits = model(xb)
            loss = lossfn(logits.reshape(-1, vocab_size), yb.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if OPT["grad_clip"] > 0:
                torch.nn.utils.clip_grad_norm_(params, OPT["grad_clip"])
            opt.step()
            steps += 1
        val_loss, bpb = prepare.evaluate(model, device)
        print(f"step {steps}: val_loss={val_loss:.4f} bpb={bpb:.4f} "
              f"({time.time() - t0:.1f}s)", flush=True)

    print(json.dumps({"val_loss": round(val_loss, 6), "bpb": round(bpb, 4),
                      "steps": steps,
                      "seconds": round(time.time() - t0, 1), "device": str(device)}))


if __name__ == "__main__":
    main()
