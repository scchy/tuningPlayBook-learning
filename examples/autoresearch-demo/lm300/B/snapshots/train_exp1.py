#!/usr/bin/env python3
"""train.py — agent 唯一可以修改的文件（模型 / 优化器 / 训练循环全在这里）。

任务：tinyshakespeare 字符级 LM。基线：nanogpt 式小 GPT。
约束（由 prepare.py 固定）：300s 墙钟预算；指标 = prepare.evaluate 的固定验证块 CE loss。

Exp1（吞吐杠杆，AD-4）：GPU 常驻数据采样 + flash SDPA + bf16 autocast + batch 32→64（P5/SU-3）。
模型形状（4L/128d/4h）、lr、优化器与基线一致——隔离吞吐变量的影响。
口径（EN-6）：末行 JSON 的 val_loss = 预算末值；best_val_loss 同报（双数披露，自基线起一致）。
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
BATCH_SIZE = 64
USE_BF16 = True
EVAL_EVERY = 25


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


def main():
    torch.manual_seed(prepare.SEED)
    np.random.seed(prepare.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ids, vocab_size, tr, _, _ = prepare.load_all()
    # GPU 常驻训练数据（仅训练区段），采样/拼块全在 GPU 上完成
    tr_data = torch.from_numpy(
        ids[tr[0]:tr[1]].astype(np.int64)).to(device)
    n_tr = tr_data.numel() - prepare.BLOCK - 1
    ar = torch.arange(prepare.BLOCK + 1, device=device)
    gen = torch.Generator(device=device)
    gen.manual_seed(prepare.SEED)

    model = GPT(vocab_size).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=OPT["lr"], betas=OPT["betas"],
                            weight_decay=OPT["weight_decay"])
    lossfn = nn.CrossEntropyLoss()

    t0, steps = time.time(), 0
    val_loss = bpb = float("nan")
    best_val = float("inf")
    train_loss_avg = float("nan")
    while time.time() - t0 < prepare.TIME_BUDGET_SECONDS:
        tsum, tn = 0.0, 0
        for _ in range(EVAL_EVERY):                 # 每 EVAL_EVERY 步查一次表
            ix = torch.randint(n_tr, (BATCH_SIZE,), device=device, generator=gen)
            chunk = tr_data[ix[:, None] + ar[None, :]]        # B x (BLOCK+1)
            xb, yb = chunk[:, :-1], chunk[:, 1:]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_BF16):
                logits = model(xb)
                loss = lossfn(logits.reshape(-1, vocab_size).float(),
                              yb.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if OPT["grad_clip"] > 0:
                torch.nn.utils.clip_grad_norm_(params, OPT["grad_clip"])
            opt.step()
            tsum += float(loss)
            tn += 1
            steps += 1
        train_loss_avg = tsum / tn
        val_loss, bpb = prepare.evaluate(model, device)
        best_val = min(best_val, val_loss)
        print(f"step {steps}: train={train_loss_avg:.4f} val_loss={val_loss:.4f} "
              f"bpb={bpb:.4f} ({time.time() - t0:.1f}s)", flush=True)

    print(json.dumps({"val_loss": round(val_loss, 6), "bpb": round(bpb, 4),
                      "best_val_loss": round(best_val, 6),
                      "steps": steps, "train_loss_last": round(train_loss_avg, 4),
                      "seconds": round(time.time() - t0, 1), "device": str(device)}))


if __name__ == "__main__":
    main()
