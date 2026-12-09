#!/usr/bin/env python3
"""train.py — R7: 退火终点前移 0.5→0.35（~105s，贴近 raw 底 98s；余同 R6）。

证据：R5 best_ema 1.4001 但末值 1.85——raw 见底(98s)后 Adam 小步仍持续记忆。
动作：cosine 在 50% 预算(150s) 完成退火至 0.5% 峰值后保持 ≈ 冻结；EMA(tau60s) 收敛到冻结 raw。

证据链：R3/R4 显示 8L/384 容量足够（best 1.42-1.44）但任何静态正则都无法把
过拟合点拉伸 ~8× 到 300s 末。R5 换结构性手段：

变量清单（预期方向）：
  1. EMA 权重平均（tau=60s，时间基）→ 平滑记忆噪声，末点 val ↓（AD-6）
  2. batch 64→256, lr 3e-3→6e-3（P5: batch 调速度/动力学；同 token 下 Adam
     步数 ~3.7×↓ → 每 epoch 记忆 ↓，结构学习随 token 仍 ↑）
  3. weight_decay 0.01→0.1 → 记忆容量 ↓
不变：8L/6H/384、dropout 0.25、warmup3%+cosine→5%、clip、seed、300s。
口径：预算末值（EMA 权重）；同时记录 raw 曲线作诊断双数（EN-6）。
回滚点：snapshots/r2.py（当前最佳 1.5300）。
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
       "dropout": 0.25}
OPT = {"optimizer": "adamw", "lr_peak": 6e-3, "weight_decay": 0.1,
       "betas": (0.9, 0.95), "grad_clip": 1.0, "fused": True,
       "warmup_frac": 0.03, "cos_floor": 0.005, "anneal_end_frac": 0.35,
       "ema_tau_s": 60.0}
BATCH_SIZE = 256
EVAL_EVERY = 40           # 固定步数间隔评估（大 batch 步速低，保持 ~10s 间隔）
AMP_DTYPE = torch.bfloat16


def lr_at(elapsed, total):
    frac = min(elapsed / total, 1.0)
    w = OPT["warmup_frac"]
    if frac < w:
        return OPT["lr_peak"] * frac / w
    p = min((frac - w) / (OPT["anneal_end_frac"] - w), 1.0)
    return OPT["lr_peak"] * (OPT["cos_floor"] + (1 - OPT["cos_floor"])
                             * 0.5 * (1 + math.cos(math.pi * p)))


class CausalSelfAttention(nn.Module):
    def __init__(self, d, n_head, dropout=0.0):
        super().__init__()
        self.n_head = n_head
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        H = self.n_head
        q = q.view(B, T, H, C // H).transpose(1, 2)
        k = k.view(B, T, H, C // H).transpose(1, 2)
        v = v.view(B, T, H, C // H).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(y))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        d = CFG["n_embd"]
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = CausalSelfAttention(d, CFG["n_head"], CFG["dropout"])
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(),
                                 nn.Linear(4 * d, d),
                                 nn.Dropout(CFG["dropout"]))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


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
        x = self.drop(self.emb(idx) + self.pos(torch.arange(T, device=idx.device)))
        for b in self.blocks:
            x = b(x)
        return self.head(self.lnf(x))


class EMA:
    """时间基 Polyak 平均：decay = exp(-dt/tau)，对步速变化稳健。"""
    def __init__(self, model, tau_s):
        self.tau = tau_s
        self.decay = 0.0
        self.sd = {k: v.detach().clone() for k, v in model.state_dict().items()
                   if v.dtype.is_floating_point}

    @torch.no_grad()
    def update(self, model, dt):
        self.decay = math.exp(-dt / self.tau)
        msd = model.state_dict()
        for k, v in self.sd.items():
            v.mul_(self.decay).add_(msd[k], alpha=1 - self.decay)

    @torch.no_grad()
    def swap_in(self, model):
        self.backup = {k: v.detach().clone() for k, v in model.state_dict().items()
                       if k in self.sd}
        model.load_state_dict(self.sd, strict=False)

    @torch.no_grad()
    def swap_out(self, model):
        model.load_state_dict(self.backup, strict=False)

# ============================ 固定流程：预算内训练 + 评估 ====================


def main():
    torch.manual_seed(prepare.SEED)
    np.random.seed(prepare.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ids, vocab_size, tr, _, _ = prepare.load_all()

    model = GPT(vocab_size).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=OPT["lr_peak"], betas=OPT["betas"],
                            weight_decay=OPT["weight_decay"],
                            fused=OPT["fused"] and device.type == "cuda")
    lossfn = nn.CrossEntropyLoss()
    ema = EMA(model, OPT["ema_tau_s"])

    rng = np.random.RandomState(prepare.SEED)
    n_tr = tr[1] - tr[0] - prepare.BLOCK - 1
    t0, steps = time.time(), 0
    val_loss = bpb = float("nan")
    best = float("inf")
    last_t = t0
    while time.time() - t0 < prepare.TIME_BUDGET_SECONDS:
        for _ in range(EVAL_EVERY):
            offs = tr[0] + rng.randint(n_tr, size=BATCH_SIZE)
            xb = torch.from_numpy(np.stack(
                [ids[o:o + prepare.BLOCK] for o in offs]).astype(np.int64)).to(device)
            yb = torch.from_numpy(np.stack(
                [ids[o + 1:o + 1 + prepare.BLOCK] for o in offs]).astype(np.int64)).to(device)
            now = time.time()
            el = now - t0
            lr = lr_at(el, prepare.TIME_BUDGET_SECONDS)
            for g in opt.param_groups:
                g["lr"] = lr
            with torch.autocast("cuda", dtype=AMP_DTYPE,
                                enabled=device.type == "cuda"):
                logits = model(xb)
                loss = lossfn(logits.reshape(-1, vocab_size), yb.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if OPT["grad_clip"] > 0:
                torch.nn.utils.clip_grad_norm_(params, OPT["grad_clip"])
            opt.step()
            ema.update(model, max(now - last_t, 1e-3))
            last_t = now
            steps += 1
        raw_val, _ = prepare.evaluate(model, device)
        ema.swap_in(model)
        val_loss, bpb = prepare.evaluate(model, device)
        ema.swap_out(model)
        best = min(best, val_loss)
        el = time.time() - t0
        print(f"step {steps}: raw={raw_val:.4f} ema_val={val_loss:.4f} "
              f"bpb={bpb:.4f} best_ema={best:.4f} lr={lr:.2e} "
              f"({el:.1f}s, {steps/el:.1f} st/s)", flush=True)

    print(json.dumps({"val_loss": round(val_loss, 6), "bpb": round(bpb, 4),
                      "best_ema": round(best, 6), "raw_end": round(raw_val, 6),
                      "steps": steps,
                      "steps_per_s": round(steps / (time.time() - t0), 2),
                      "seconds": round(time.time() - t0, 1),
                      "device": str(device)}))

    # ---- v2.1 收尾契约：最终模型 = EMA 权重 ----
    def predict_fn(xb):
        model.eval()
        with torch.no_grad():
            ema.swap_in(model)
            out = model(xb.to(device))
            ema.swap_out(model)
        return out
    prepare.finalize(predict_fn)


if __name__ == "__main__":
    main()
