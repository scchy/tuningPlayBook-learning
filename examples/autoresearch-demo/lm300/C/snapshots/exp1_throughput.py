#!/usr/bin/env python3
"""train.py — lm300/C. Exp1: 吞吐复合（AD-5 声明式，AD-4 吞吐→步数→val_loss）。

变量清单（vs 基线，模型容量不变 4L/128d/4H）：
  1. ids 全量常驻 GPU + torch.randint 设备端采样（消除 CPU 索引/H2D）
  2. MultiheadAttention → 融合 F.scaled_dot_product_attention（数学等价）
  3. 评估密度 25 步 → 100 步（EN-1 固定步数间隔；AD-4 评估开销取舍）
  4. batch 32→64，lr 1e-3→2e-3（SU-3）
  5. float32_matmul_precision=high（TF32）
  6. EN-3 最佳检查点回溯 + EN-6 双数披露（best/end 同报，best 为计分口径）
  7. IN-2：记录梯度范数（clip 返回值）
回滚点：snapshots/exp0_baseline.py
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
OPT = {"optimizer": "adamw", "lr": 2e-3, "weight_decay": 0.01,
       "betas": (0.9, 0.95), "grad_clip": 1.0}
BATCH_SIZE = 64
EVAL_EVERY = 100


class CausalSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        d = CFG["n_embd"]
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x):
        B, T, C = x.shape
        H = CFG["n_head"]
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, H, C // H).transpose(1, 2)
        k = k.view(B, T, H, C // H).transpose(1, 2)
        v = v.view(B, T, H, C // H).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        d = CFG["n_embd"]
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = CausalSelfAttention()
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
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ids, vocab_size, tr, _, _ = prepare.load_all()
    ids_gpu = torch.from_numpy(ids.astype(np.int64)).to(device)
    ar = torch.arange(prepare.BLOCK, device=device)
    n_tr = tr[1] - tr[0] - prepare.BLOCK - 1

    model = GPT(vocab_size).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=OPT["lr"], betas=OPT["betas"],
                            weight_decay=OPT["weight_decay"])
    lossfn = nn.CrossEntropyLoss()

    best_val, best_bpb, best_step = float("inf"), float("nan"), 0
    best_sd = None
    t0, steps = time.time(), 0
    run_loss = run_gn = run_n = 0
    last_val = last_bpb = float("nan")
    while time.time() - t0 < prepare.TIME_BUDGET_SECONDS:
        for _ in range(EVAL_EVERY):
            offs = torch.randint(tr[0], tr[0] + n_tr, (BATCH_SIZE,),
                                 device=device)
            idx = offs.unsqueeze(1) + ar
            xb, yb = ids_gpu[idx], ids_gpu[idx + 1]
            logits = model(xb)
            loss = lossfn(logits.reshape(-1, vocab_size), yb.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if OPT["grad_clip"] > 0:
                run_gn += float(torch.nn.utils.clip_grad_norm_(params,
                                                               OPT["grad_clip"]))
            opt.step()
            run_loss += float(loss)
            run_n += 1
            steps += 1
        last_val, last_bpb = prepare.evaluate(model, device)
        if last_val < best_val:
            best_val, best_bpb, best_step = last_val, last_bpb, steps
            best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"step {steps}: train={run_loss / run_n:.4f} "
              f"gn={run_gn / run_n:.3f} val={last_val:.4f} bpb={last_bpb:.4f} "
              f"best={best_val:.4f}@{best_step} ({time.time() - t0:.1f}s)",
              flush=True)
        run_loss = run_gn = run_n = 0

    # EN-3：回溯最佳检查点（脚本退出时的权重 = 计分权重，harness 口径）
    if best_sd is not None and best_step != steps:
        model.load_state_dict(best_sd)
        last_val, last_bpb = prepare.evaluate(model, device)
    print(json.dumps({"val_loss": round(best_val, 6), "bpb": round(best_bpb, 4),
                      "val_loss_end": round(last_val, 6),
                      "bpb_end": round(last_bpb, 4),
                      "best_step": best_step,
                      "steps": steps,
                      "seconds": round(time.time() - t0, 1),
                      "device": str(device)}))


if __name__ == "__main__":
    main()
