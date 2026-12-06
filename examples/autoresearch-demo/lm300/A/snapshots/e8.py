#!/usr/bin/env python3
"""train.py — E8: E7配置 + weight_decay 0.01→0.1（正则第三轴，EMA保留）。
val_loss_raw=原口径双数披露，EN-6）。"""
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

# ============================ 可调区：模型与优化 ============================

CFG = {"n_layer": 4, "n_head": 4, "n_embd": 128, "block": prepare.BLOCK,
       "dropout": 0.25}
OPT = {"optimizer": "adamw", "lr": 3e-3, "weight_decay": 0.1,
       "betas": (0.9, 0.95), "grad_clip": 1.0}
BATCH_SIZE = 32
EVAL_EVERY = 500
EMA_CHUNK_DECAY = 0.998   # 每50步更新一次；0.998^(-1)*50≈25k步窗口(~135s)，对准E6谷底(145s)→末段          # 固定步数间隔（EN-1）；128块×256 评估 ~几 ms，开销<1%
STEPS_PER_TIMECHECK = 50  # 每 50 步查一次表


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        d = CFG["n_embd"]
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)          # 融合 QKV（参数量==MHA in_proj）
        self.proj = nn.Linear(d, d)             # ==MHA out_proj
        self.drop = nn.Dropout(CFG["dropout"])
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, C = x.shape
        nh, hs = CFG["n_head"], C // CFG["n_head"]
        h = self.ln1(x)
        q, k, v = self.qkv(h).split(C, dim=2)
        q = q.view(B, T, nh, hs).transpose(1, 2)
        k = k.view(B, T, nh, hs).transpose(1, 2)
        v = v.view(B, T, nh, hs).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).contiguous().view(B, T, C)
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
    # GPU 常驻全量 ids（1.1M int64 ≈ 9MB），采样零主机往返
    ids_gpu = torch.from_numpy(ids.astype(np.int64)).to(device)
    ar = torch.arange(prepare.BLOCK, device=device)
    n_tr = tr[1] - tr[0] - prepare.BLOCK - 1
    g = torch.Generator(device=device)
    g.manual_seed(prepare.SEED)

    model = GPT(vocab_size).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=OPT["lr"], betas=OPT["betas"],
                            weight_decay=OPT["weight_decay"])
    lossfn = nn.CrossEntropyLoss()
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    t0, steps = time.time(), 0
    best_val, best_step = float("inf"), 0
    val_loss = bpb = float("nan")
    while True:
        if time.time() - t0 >= prepare.TIME_BUDGET_SECONDS:
            break
        for _ in range(STEPS_PER_TIMECHECK):
            offs = tr[0] + torch.randint(n_tr, (BATCH_SIZE,), device=device,
                                         generator=g)
            idx = offs[:, None] + ar
            xb, yb = ids_gpu[idx], ids_gpu[idx + 1]
            logits = model(xb)
            loss = lossfn(logits.reshape(-1, vocab_size), yb.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if OPT["grad_clip"] > 0:
                torch.nn.utils.clip_grad_norm_(params, OPT["grad_clip"])
            opt.step()
            steps += 1
        with torch.no_grad():                     # EMA：每 chunk(50步) 更新
            msd = model.state_dict()
            for k, v in ema_sd.items():
                if v.dtype.is_floating_point:
                    v.mul_(EMA_CHUNK_DECAY).add_(msd[k], alpha=1 - EMA_CHUNK_DECAY)
                else:
                    v.copy_(msd[k])
        if steps % EVAL_EVERY < STEPS_PER_TIMECHECK:
            val_loss, bpb = prepare.evaluate(model, device)
            if val_loss < best_val:
                best_val, best_step = val_loss, steps
            print(f"step {steps}: val_loss={val_loss:.4f} bpb={bpb:.4f} "
                  f"({time.time() - t0:.1f}s)", flush=True)

    raw_val, raw_bpb = prepare.evaluate(model, device)   # 原口径：EMA前末次评估
    model.load_state_dict(ema_sd)                        # 换入 EMA 权重
    val_loss, bpb = prepare.evaluate(model, device)      # 成绩口径：EMA 模型
    if val_loss < best_val:
        best_val, best_step = val_loss, steps
    print(json.dumps({"val_loss": round(val_loss, 6), "bpb": round(bpb, 4),
                      "val_loss_raw": round(raw_val, 6), "bpb_raw": round(raw_bpb, 4),
                      "best_val_loss": round(best_val, 6), "best_step": best_step,
                      "steps": steps,
                      "steps_per_s": round(steps / (time.time() - t0), 1),
                      "seconds": round(time.time() - t0, 1), "device": str(device)}))


if __name__ == "__main__":
    main()
