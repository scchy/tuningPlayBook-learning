#!/usr/bin/env python3
"""train.py — R7: R4b 集成 + 成员内 top-checkpoint 平均（SWA）。
动机（R1-R3 证据）：单模型 val 谷在 ~45s 到达，其后 250s 预算被记忆化浪费。
方案：把 296s 切成 5 片，每片从不同种子训练一个 8L/384d 成员（各自
warmup+cosine + best-on-val checkpoint），predict_fn = 各成员 logits 均值
（prepare 契约明确允许集成）。单成员机制全部沿用 R3（22 步/s 已验证）。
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

CFG = {"n_layer": 8, "n_head": 6, "n_embd": 384, "block": prepare.BLOCK,
       "dropout": 0.1}
OPT = {"optimizer": "adamw", "lr": 2.5e-3, "weight_decay": 0.05,
       "betas": (0.9, 0.95), "grad_clip": 1.0, "fused": True}
BATCH_SIZE = 64
N_MODELS = 5
WARMUP_STEPS = 60
EVAL_EVERY = 150
TIME_MARGIN = 6.0
SWA_BAND = 0.02      # val 距最优 <band 的检查点进入平均


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        d = CFG["n_embd"]
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(),
                                 nn.Linear(4 * d, d))
        self.drop = nn.Dropout(CFG["dropout"])
        self.n_head = CFG["n_head"]

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=CFG["dropout"]
                                           if self.training else 0.0)
        a = a.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.drop(self.proj(a))
        return x + self.drop(self.mlp(self.ln2(x)))


class GPT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        d = CFG["n_embd"]
        self.emb = nn.Embedding(vocab_size, d)
        self.pos = nn.Embedding(CFG["block"], d)
        self.drop = nn.Dropout(CFG["dropout"])
        self.blocks = nn.ModuleList([Block() for _ in range(CFG["n_layer"])])
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size)

    def forward(self, idx):
        T = idx.shape[1]
        x = self.drop(self.emb(idx) + self.pos(
            torch.arange(T, device=idx.device)))
        for b in self.blocks:
            x = b(x)
        return self.head(self.lnf(x))

# ============================ 固定流程：分片训练 + 集成评估 ==================


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")

    ids, vocab_size, tr, _, _ = prepare.load_all()

    ids_t = torch.from_numpy(ids.astype(np.int64)).to(device)
    ar = torch.arange(prepare.BLOCK + 1, device=device)
    n_tr = tr[1] - tr[0] - prepare.BLOCK - 1

    t0 = time.time()
    budget = prepare.TIME_BUDGET_SECONDS - TIME_MARGIN
    slice_len = budget / N_MODELS
    lossfn = nn.CrossEntropyLoss()
    members = []

    for m in range(N_MODELS):
        torch.manual_seed(prepare.SEED + 1000 * m)   # 初始化+数据顺序多样性
        np.random.seed(prepare.SEED + 1000 * m)
        model = GPT(vocab_size).to(device)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=OPT["lr"], betas=OPT["betas"],
                                weight_decay=OPT["weight_decay"], fused=True)
        slice_end = t0 + (m + 1) * slice_len
        if m == N_MODELS - 1:
            slice_end = t0 + budget
        steps_m, best_val, best_sd = 0, float("inf"), None
        loss_window = torch.zeros((), device=device)
        swa_sum, swa_cnt = None, 0

        while time.time() < slice_end:
            frac = (time.time() - (slice_end - slice_len)) / slice_len
            frac = min(max(frac, 0.0), 1.0)
            if steps_m < WARMUP_STEPS:
                lr = OPT["lr"] * (steps_m + 1) / WARMUP_STEPS
            else:
                lr = OPT["lr"] * (0.05 + 0.475 * (1.0 + math.cos(math.pi * frac)))
            for g in opt.param_groups:
                g["lr"] = lr

            offs = torch.randint(0, n_tr, (BATCH_SIZE,), device=device)
            buf = ids_t[offs[:, None] + ar]
            xb, yb = buf[:, :-1], buf[:, 1:]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb)
                loss = lossfn(logits.reshape(-1, vocab_size).float(),
                              yb.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, OPT["grad_clip"])
            opt.step()
            loss_window += loss.detach()
            steps_m += 1

            if steps_m % EVAL_EVERY == 0:
                val_loss, _ = prepare.evaluate(model, device)
                if val_loss < best_val:
                    best_val = val_loss
                    best_sd = {k: v.detach().clone()
                               for k, v in model.state_dict().items()}
                if val_loss < best_val + SWA_BAND:
                    sd = model.state_dict()
                    if swa_sum is None:
                        swa_sum = {k: v.detach().float().clone()
                                   for k, v in sd.items()}
                    else:
                        for k, v in sd.items():
                            swa_sum[k] += v.detach().float()
                    swa_cnt += 1
                print(f"  m{m} step {steps_m}: "
                      f"train={float(loss_window)/EVAL_EVERY:.4f} "
                      f"val={val_loss:.4f} lr={lr:.2e} "
                      f"({time.time()-t0:.1f}s)", flush=True)
                loss_window.zero_()

        if best_sd is not None:
            model.load_state_dict(best_sd)
        b_val, _ = prepare.evaluate(model, device)
        pick = "best"
        if swa_cnt >= 2:
            swa_sd = {k: (v / swa_cnt).to(best_sd[k].dtype)
                      for k, v in swa_sum.items()}
            model.load_state_dict(swa_sd)
            s_val, _ = prepare.evaluate(model, device)
            if s_val < b_val:
                pick = f"swa({swa_cnt})"
            else:
                model.load_state_dict(best_sd)
        else:
            s_val = float("inf")
        model.eval()
        members.append(model)
        m_val, m_bpb = prepare.evaluate(model, device)
        print(f"[member {m}] val={m_val:.4f} (best={b_val:.4f} "
              f"swa={s_val:.4f} n={swa_cnt} pick={pick}) bpb={m_bpb:.4f} "
              f"steps={steps_m} ({time.time()-t0:.1f}s)", flush=True)

    # ---------------- 集成 predict_fn：logits 均值（契约通道）----------------
    def predict_fn(xb: torch.LongTensor):
        x = xb.to(device)
        with torch.no_grad():
            out = torch.stack([m(x).float() for m in members]).mean(0)
        return out

    print(json.dumps({"n_members": len(members),
                      "seconds": round(time.time() - t0, 1),
                      "device": str(device)}), flush=True)
    prepare.finalize(predict_fn)


if __name__ == "__main__":
    main()
