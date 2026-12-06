#!/usr/bin/env python3
"""train.py — agent 唯一可以修改的文件（模型 / 优化器 / 训练循环全在这里）。

任务：tinyshakespeare 字符级 LM。约束（由 prepare.py 固定）：300s 墙钟预算；
指标 = prepare.evaluate 的固定验证块 CE loss。

Exp5（规模探针：成员 8L/512d，AD-6 时间分片集成 + AN-4 成员完整退火）：300s 切成 N_MEMBERS 个独立成员
（不同初始化与数据顺序 → 去相关），每个成员在自己的时间片内做 warmup+cosine
完整退火（成员末点≈成员最优），最终模型 = 成员概率算术平均（CE 正确口径：
返回 log(mean softmax(logits))，经 prepare.evaluate 的 log_softmax 后保持归一）。
依据：AD-6（集成是平台期后的下一级收益，本仓库消融 B 臂证据）、AN-4、P4。
回滚点：snapshots/train_exp3.py
口径（EN-6）：末行 val_loss = 预算末值（=集成模型评估）；best_val_loss 双数披露。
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

N_MEMBERS = 3                          # 时间分片成员数
CFG = {"n_layer": 8, "n_head": 8, "n_embd": 512, "block": prepare.BLOCK,
       "dropout": 0.4}
OPT = {"optimizer": "adamw", "lr": 1.4e-3, "weight_decay": 0.1,
       "betas": (0.9, 0.95), "grad_clip": 1.0}
BATCH_SIZE = 64
USE_BF16 = True
EVAL_EVERY = 50
WARMUP_FRAC = 0.03
LR_DECAY_FRAC = 0.1
SEED_OFFSET = 10000            # AD-1 方差复跑：整体种子偏移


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


class Ensemble(nn.Module):
    """成员概率算术平均。返回 log q（已归一），经 CE 的 log_softmax 后不变。"""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, idx):
        ps = [F.softmax(m(idx).float(), dim=-1) for m in self.members]
        q = torch.stack(ps, 0).mean(0)
        return torch.log(q + 1e-8)

# ============================ 固定流程：预算内训练 + 评估 ====================


def lr_at(p):
    if p < WARMUP_FRAC:
        return OPT["lr"] * p / WARMUP_FRAC
    w = (p - WARMUP_FRAC) / (1.0 - WARMUP_FRAC)
    return OPT["lr"] * (LR_DECAY_FRAC + (1 - LR_DECAY_FRAC)
                        * 0.5 * (1 + math.cos(math.pi * w)))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    np.random.seed(prepare.SEED)

    ids, vocab_size, tr, _, _ = prepare.load_all()
    tr_data = torch.from_numpy(
        ids[tr[0]:tr[1]].astype(np.int64)).to(device)
    n_tr = tr_data.numel() - prepare.BLOCK - 1
    ar = torch.arange(prepare.BLOCK + 1, device=device)
    lossfn = nn.CrossEntropyLoss()

    budget = prepare.TIME_BUDGET_SECONDS
    t0 = time.time()
    member_budget = budget / N_MEMBERS
    members, member_finals = [], []
    best_val = float("inf")

    for mi in range(N_MEMBERS):
        torch.manual_seed(prepare.SEED + SEED_OFFSET + mi)        # 独立初始化（去相关）
        gen = torch.Generator(device=device)
        gen.manual_seed(prepare.SEED + 1000 + SEED_OFFSET + mi)   # 独立数据顺序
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
        steps = 0
        mt0 = time.time()
        while time.time() - mt0 < member_budget:
            tsum, tn = 0.0, 0
            for _ in range(EVAL_EVERY):
                p = (time.time() - mt0) / member_budget
                lr = lr_at(p)
                for g in opt.param_groups:
                    g["lr"] = lr
                ix = torch.randint(n_tr, (BATCH_SIZE,), device=device,
                                   generator=gen)
                chunk = tr_data[ix[:, None] + ar[None, :]]
                xb, yb = chunk[:, :-1], chunk[:, 1:]
                with torch.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=USE_BF16):
                    logits = model(xb)
                    loss = lossfn(logits.reshape(-1, vocab_size).float(),
                                  yb.reshape(-1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if OPT["grad_clip"] > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                   OPT["grad_clip"])
                opt.step()
                tsum += float(loss.detach())
                tn += 1
                steps += 1
            val_loss, bpb = prepare.evaluate(model, device)
            best_val = min(best_val, val_loss)
            print(f"m{mi} step {steps}: train={tsum/tn:.4f} val_loss={val_loss:.4f} "
                  f"lr={lr:.2e} ({time.time() - t0:.1f}s)", flush=True)
        members.append(model)
        fv, fb = prepare.evaluate(model, device)
        member_finals.append(round(fv, 4))
        print(f"== member {mi} done: final_val={fv:.4f} "
              f"({time.time() - t0:.1f}s)", flush=True)

    ens = Ensemble(members).to(device)
    val_loss, bpb = prepare.evaluate(ens, device)
    te_loss, te_bpb = prepare.evaluate(ens, device, split="te")
    print(f"test_loss={te_loss:.6f} test_bpb={te_bpb:.4f}")
    print(json.dumps({"val_loss": round(val_loss, 6), "bpb": round(bpb, 4),
                      "best_val_loss": round(min(best_val, val_loss), 6),
                      "member_finals": member_finals, "members": N_MEMBERS,
                      "test_loss": round(te_loss, 6),
                      "seconds": round(time.time() - t0, 1),
                      "device": str(device)}))


if __name__ == "__main__":
    main()
