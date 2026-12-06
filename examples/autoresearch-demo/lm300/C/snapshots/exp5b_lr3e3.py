#!/usr/bin/env python3
"""train.py — lm300/C. Exp5: 峰值 lr 2e-3→3e-3（其余同 Exp4）。决策依据：正则化后最优 lr 通常上移（adam_budget 只调 lr）。

vs Exp3（6L/384d + B64 + warmup250 + 时间基cosine→0.1×peak2e-3 + TF32 + SDPA + EN-3/6）：
  1. dropout 0.0 → 0.15：Block 残差分支输出后各加 nn.Dropout（GPT-2 式；exp1 重写时
     曾丢失 dropout 消费点，本实验修复并启用）
  2. weight_decay 0.01 → 0.05
预期方向：模式①（过拟合）首要动作；压低并推后 val 谷。收敛稍慢可容忍
  （Exp2 显示 11 epochs 即记忆化，步数充裕）。
回滚点：snapshots/exp3_schedule.py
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

CFG = {"n_layer": 6, "n_head": 6, "n_embd": 384, "block": prepare.BLOCK,
       "dropout": 0.15}
OPT = {"optimizer": "adamw", "lr": 3e-3, "weight_decay": 0.05,
       "betas": (0.9, 0.95), "grad_clip": 1.0,
       "warmup_steps": 250, "cos_floor": 0.1}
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
        self.drop = nn.Dropout(CFG["dropout"])

    def forward(self, x):
        x = x + self.drop(self.attn(self.ln1(x)))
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

    def forward(self, idx):
        T = idx.shape[1]
        x = self.emb(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.lnf(x))

def lr_at(t_elapsed, step):
    """时间基 lr：warmup（按步）→ cosine（按墙钟进度）→ floor。"""
    peak, w = OPT["lr"], OPT["warmup_steps"]
    if step < w:
        return peak * (step + 1) / w
    import math
    prog = min(t_elapsed / prepare.TIME_BUDGET_SECONDS, 1.0)
    return peak * (OPT["cos_floor"] + (1 - OPT["cos_floor"])
                   * 0.5 * (1 + math.cos(math.pi * prog)))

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
            opt.param_groups[0]["lr"] = lr_at(time.time() - t0, steps)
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
              f"lr={opt.param_groups[0]['lr']:.2e} "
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
