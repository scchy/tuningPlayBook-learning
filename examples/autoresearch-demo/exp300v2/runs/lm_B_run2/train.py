#!/usr/bin/env python3
"""train.py — R7: 集成策略。8 个子模型 × 36s 独立训练（各自完整
warmup+cosine 退火 + best-ckpt 恢复，不同初始化与数据顺序），
logits 平均作为 predict_fn。依据: R2-R5 显示单模型有效训练窗口 ~30s,
300s 预算的其余时间集成可兑换为方差下降。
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

CFG = {"n_layer": 6, "n_head": 6, "n_embd": 384, "block": prepare.BLOCK,
       "dropout": 0.0}
LR, LR_MIN = 3e-3, 3e-4
WARMUP_FRAC = 0.04
WD = 0.1
BATCH = 64
EVAL_EVERY = 100
N_ENS = 8
SUB_BUDGET = 36.0


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        d = CFG["n_embd"]
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(),
                                 nn.Linear(4 * d, d))
        self.n_head = CFG["n_head"]
        self.hd = d // self.n_head

    def forward(self, x):
        B, T, C = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.hd).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.hd).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.hd).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(a)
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


def train_one(i, ids_gpu, win, n_tr, tr0, vocab_size, device, budget):
    torch.manual_seed(prepare.SEED + 10 * i)
    gen = torch.Generator(device="cuda").manual_seed(prepare.SEED + 1000 * i)
    model = GPT(vocab_size).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, betas=(0.9, 0.95), weight_decay=WD)

    def lr_at(frac):
        if frac < WARMUP_FRAC:
            return LR * (0.2 + 0.8 * frac / WARMUP_FRAC)
        p = (frac - WARMUP_FRAC) / (1 - WARMUP_FRAC)
        return LR_MIN + 0.5 * (LR - LR_MIN) * (1 + math.cos(math.pi * p))

    t0, steps = time.time(), 0
    best, best_state = float("inf"), None
    while True:
        el = time.time() - t0
        if el >= budget:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(el / budget)
        for _ in range(EVAL_EVERY):
            if time.time() - t0 >= budget:
                break
            offs = torch.randint(n_tr, (BATCH,), device=device, generator=gen) + tr0
            seq = ids_gpu[offs[:, None] + win[None, :]]
            xb, yb = seq[:, :-1], seq[:, 1:]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb)
                loss = F.cross_entropy(logits.float().reshape(-1, vocab_size),
                                       yb.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            steps += 1
        val_loss, bpb = prepare.evaluate(model, device)
        if val_loss < best:
            best = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"[ens {i}] steps={steps} best={best:.4f} "
          f"({time.time() - t0:.1f}s)", flush=True)
    return model, best


def main():
    device = torch.device("cuda")
    ids, vocab_size, tr, _, _ = prepare.load_all()
    ids_gpu = torch.from_numpy(ids.astype(np.int64)).to(device)
    win = torch.arange(prepare.BLOCK + 1, device=device)
    n_tr = tr[1] - tr[0] - prepare.BLOCK - 1

    models, singles = [], []
    t_all = time.time()
    for i in range(N_ENS):
        if time.time() - t_all > prepare.TIME_BUDGET_SECONDS - SUB_BUDGET * 0.3:
            print(f"[ens] 预算不足, 停止于 {i} 个模型", flush=True)
            break
        m, b = train_one(i, ids_gpu, win, n_tr, tr[0], vocab_size, device,
                         SUB_BUDGET)
        models.append(m)
        singles.append(b)

    for m in models:
        m.eval()

    def predict_fn(xb):
        xb = xb.to(device)
        out = None
        with torch.no_grad():
            for m in models:
                lg = m(xb).float()
                out = lg if out is None else out + lg
        return out / len(models)

    # 集成中间成绩
    val_loss, bpb = prepare._score_fn(predict_fn, "va")
    print(json.dumps({"ens_val_loss": round(val_loss, 6),
                      "mean_single": round(float(np.mean(singles)), 4),
                      "n_models": len(models),
                      "seconds": round(time.time() - t_all, 1)}), flush=True)

    prepare.finalize(predict_fn)


if __name__ == "__main__":
    main()
