#!/usr/bin/env python3
"""train.py — R4: 自适应尾段集成（AD-6）+ R3 最优正则配置

机制（在 R2/R3 基础上唯一新增的 scientific 变量）：
  - 训练成员 A；若 t>90s 且连续 2 次评估 EMA-val 超过历史最佳 +0.03（过拟合确诊），
    冻结 A 的最佳权重，剩余预算用独立种子训练成员 B（各自完整 warmup+cosine）
  - predict_fn 候选 = {A-best(raw/EMA), B-best(raw/EMA), A+B logits 平均}，
    在固定全量 val 上取最小者（选择机制，双数披露 EN-6）
  - 未触发 → 退化为单模型（与 R2/R3 同行为）
沿用：R2 工程吞吐栈（GPU 数据/SDPA/bf16/fused AdamW/稀疏评估）+ R2 选择口径。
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

# ============================ 可调区 ============================

CFG = {"n_layer": 8, "n_head": 12, "n_embd": 384, "block": prepare.BLOCK,
       "dropout": 0.25}
OPT = {"lr": 4e-3, "weight_decay": 0.1, "betas": (0.9, 0.95),
       "grad_clip": 1.0, "warm_frac": 0.02, "min_lr_frac": 0.05}
BATCH_SIZE = 64
EMA_DECAY = 0.9995
EVAL_EVERY = 100
ENSEMBLE = {"enable": True, "min_t": float(os.environ.get("ENS_MIN_T", 90.0)),
            "margin": float(os.environ.get("ENS_MARGIN", 0.03)),
            "patience": 2, "seed_b": 1234, "max_members": 3}

BUDGET = float(os.environ.get("TRAIN_SECONDS", prepare.TIME_BUDGET_SECONDS))


class Block(nn.Module):
    def __init__(self, d, h, p):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.fc1 = nn.Linear(d, 4 * d, bias=False)
        self.fc2 = nn.Linear(4 * d, d, bias=False)
        self.drop = nn.Dropout(p)

    def forward(self, x):
        B, T, C = x.shape
        h = CFG["n_head"]
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=2)
        q = q.view(B, T, h, C // h).transpose(1, 2)
        k = k.view(B, T, h, C // h).transpose(1, 2)
        v = v.view(B, T, h, C // h).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=CFG["dropout"] if self.training else 0.0)
        y = y.transpose(1, 2).reshape(B, T, C)
        x = x + self.drop(self.proj(y))
        x = x + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(x)))))
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        d = CFG["n_embd"]
        self.emb = nn.Embedding(vocab_size, d)
        self.pos = nn.Embedding(CFG["block"], d)
        self.drop = nn.Dropout(CFG["dropout"])
        self.blocks = nn.ModuleList(
            [Block(d, CFG["n_head"], CFG["dropout"])
             for _ in range(CFG["n_layer"])])
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.head.weight = self.emb.weight
        self.apply(self._init)
        for pn, p in self.named_parameters():
            if pn.endswith("proj.weight") or pn.endswith("fc2.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * CFG["n_layer"]))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, idx):
        T = idx.shape[1]
        x = self.drop(self.emb(idx) + self.pos(
            torch.arange(T, device=idx.device)))
        for b in self.blocks:
            x = b(x)
        return self.head(self.lnf(x))


def fast_eval(model, Xva, Yva, batch=128):
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, Xva.shape[0], batch):
            logits = model(Xva[i:i + batch])
            tot += float(F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                Yva[i:i + batch].reshape(-1), reduction="sum"))
            n += Xva[i:i + batch].numel()
    model.train()
    return tot / n


def lr_mult(t, t0, t_end):
    span = max(t_end - t0, 1e-9)
    f = min((t - t0) / span, 1.0)
    if f < OPT["warm_frac"]:
        return f / OPT["warm_frac"]
    pr = (f - OPT["warm_frac"]) / (1 - OPT["warm_frac"])
    return OPT["min_lr_frac"] + (1 - OPT["min_lr_frac"]) * 0.5 * (
        1 + math.cos(math.pi * pr))


def train_phase(tag, model, t_dur, stop_on_overfit,
                ids_gpu, tr, n_off, ar, vocab_size, Xva, Yva, device):
    """训练一个成员；返回 (best_raw, best_raw_state, best_ema, best_ema_state,
    t_stop, ema_model)"""
    model.to(device)
    model.train()
    decay, no_decay = [], []
    for p in model.parameters():
        (decay if p.dim() >= 2 else no_decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": OPT["weight_decay"]},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=OPT["lr"], betas=OPT["betas"], fused=True)
    sd = model.state_dict()
    ema_keys = list(sd.keys())
    ema_ts = [sd[k].clone() for k in ema_keys]
    param_ts = [sd[k] for k in ema_keys]
    ema_model = GPT(vocab_size).to(device)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    t0 = time.time()
    steps = 0
    best = {"raw": float("inf"), "ema": float("inf")}
    best_raw_state, best_ema_state = None, None
    loss_acc = torch.zeros((), device=device)
    loss_cnt = 0
    bad_streak = 0
    stopped_early = False
    hist = []

    while True:
        t = time.time() - t0
        if t >= t_dur:
            break
        lr = OPT["lr"] * lr_mult(t, 0.0, t_dur)
        for g in opt.param_groups:
            g["lr"] = lr
        offs = torch.randint(0, n_off, (BATCH_SIZE,), device=device)
        w = ids_gpu[(tr[0] + offs)[:, None] + ar]
        xb, yb = w[:, :-1], w[:, 1:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, vocab_size),
                                   yb.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if OPT["grad_clip"] > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), OPT["grad_clip"])
        opt.step()
        steps += 1
        loss_acc += loss.detach()
        loss_cnt += 1
        with torch.no_grad():
            d = min(EMA_DECAY, (1 + steps) / (10 + steps))
            torch._foreach_mul_(ema_ts, d)
            torch._foreach_add_(ema_ts, param_ts, alpha=1 - d)

        if steps % EVAL_EVERY == 0:
            ev = fast_eval(model, Xva, Yva)
            ema_model.load_state_dict(
                {k: v for k, v in zip(ema_keys, ema_ts)}, strict=True)
            ee = fast_eval(ema_model, Xva, Yva)
            improved = ee < best["ema"] - 1e-4
            if ev < best["raw"]:
                best["raw"] = ev
                best_raw_state = {k: v.detach().clone()
                                  for k, v in zip(ema_keys, param_ts)}
            if ee < best["ema"]:
                best["ema"] = ee
                best_ema_state = {k: v.clone() for k, v in zip(ema_keys, ema_ts)}
            hist.append((steps, round(t, 1), round(float(loss_acc) / max(loss_cnt, 1), 4),
                         round(ev, 4), round(ee, 4)))
            print(f"[{tag}] step {steps} t={t:.0f}s lr={lr:.2e} "
                  f"train={float(loss_acc)/max(loss_cnt,1):.4f} "
                  f"val={ev:.4f} ema_val={ee:.4f}", flush=True)
            loss_acc.zero_()
            loss_cnt = 0
            if stop_on_overfit and (time.time() - t0) > ENSEMBLE["min_t"]:
                if ee > best["ema"] + ENSEMBLE["margin"]:
                    bad_streak += 1
                else:
                    bad_streak = 0
                if bad_streak >= ENSEMBLE["patience"]:
                    stopped_early = True
                    break

    final_raw = fast_eval(model, Xva, Yva)
    ema_model.load_state_dict({k: v for k, v in zip(ema_keys, ema_ts)},
                              strict=True)
    final_ema = fast_eval(ema_model, Xva, Yva)
    if final_raw < best["raw"]:
        best["raw"] = final_raw
        best_raw_state = {k: v.detach().clone()
                          for k, v in zip(ema_keys, param_ts)}
    if final_ema < best["ema"]:
        best["ema"] = final_ema
        best_ema_state = {k: v.clone() for k, v in zip(ema_keys, ema_ts)}
    t_stop = time.time() - t0
    print(f"[{tag}] phase done t={t_stop:.0f}s steps={steps} "
          f"best_raw={best['raw']:.4f} best_ema={best['ema']:.4f} "
          f"early_stop={stopped_early}", flush=True)
    return best, best_raw_state, best_ema_state, ema_model, t_stop, steps, hist


def main():
    torch.manual_seed(prepare.SEED)
    np.random.seed(prepare.SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")

    ids, vocab_size, tr, _, _ = prepare.load_all()
    ids_gpu = torch.from_numpy(ids.astype(np.int64)).to(device)
    Xva = torch.from_numpy(prepare.eval_blocks("va")[0].astype(np.int64)).to(device)
    Yva = torch.from_numpy(prepare.eval_blocks("va")[1].astype(np.int64)).to(device)
    ar = torch.arange(prepare.BLOCK + 1, device=device)
    n_off = (tr[1] - tr[0]) - prepare.BLOCK - 1

    wall0 = time.time()
    members = []          # [(model, best_state), ...]
    for i in range(ENSEMBLE["max_members"]):
        elapsed = time.time() - wall0
        if elapsed >= BUDGET - 15.0:
            break
        if i == 0:
            torch.manual_seed(prepare.SEED)
        else:
            torch.manual_seed(ENSEMBLE["seed_b"] + 7 * (i - 1))
        model = GPT(vocab_size)
        elapsed = time.time() - wall0
        t_dur = BUDGET - elapsed
        best, raw_s, ema_s, _, t_stop, nsteps, _ = train_phase(
            f"M{i}", model, t_dur, ENSEMBLE["enable"],
            ids_gpu, tr, n_off, ar, vocab_size, Xva, Yva, device)
        state = ema_s if best["ema"] <= best["raw"] else raw_s
        members.append((model, state, min(best["raw"], best["ema"])))
        if t_stop >= t_dur - 0.5:      # 跑满剩余预算：不再开新成员
            break

    # ---------------- 终局选择（子集 × 2 组合规则）+ EN-6 + finalize ----------------
    for model, state, _ in members:
        model.load_state_dict(state)
        model.eval()

    with torch.no_grad():                      # 一次性缓存各成员 val logits
        member_logits = [m[0](Xva).float() for m in members]
    Yflat = Yva.reshape(-1)
    V = vocab_size

    def ce_of(logits):
        return float(F.cross_entropy(logits.reshape(-1, V), Yflat))

    from itertools import combinations
    cands, cand_rules = {}, {}
    for r in range(1, len(members) + 1):
        for idxs in combinations(range(len(members)), r):
            name = "+".join(f"M{j}" for j in idxs)
            stack = torch.stack([member_logits[j] for j in idxs])
            cands[name] = ce_of(stack.mean(0))               # 算术 logits 平均
            cand_rules[name] = "logit"
            lp = torch.stack([F.log_softmax(member_logits[j], -1)
                              for j in idxs]).mean(0)
            cands[name + "|lp"] = ce_of(lp)                  # log-prob 几何平均
            cand_rules[name + "|lp"] = "logprob"
    choice = min(cands, key=cands.get)
    chosen_idxs = [int(c[1:]) for c in choice.split("|")[0].split("+")]
    rule = cand_rules[choice]

    def predict_fn(xb):
        xb = xb.to(device).long()
        k = len(chosen_idxs)
        with torch.no_grad():
            outs = [members[j][0](xb).float() for j in chosen_idxs]
            if rule == "logprob":
                return torch.stack([F.log_softmax(o, -1) for o in outs]).mean(0)
            return sum(outs) / k

    print(json.dumps({
        "round": "R7", "n_members": len(members),
        "member_singles": [round(m[2], 4) for m in members],
        "cands": {k: round(v, 4) for k, v in cands.items()},
        "choice": choice}), flush=True)
    prepare.finalize(predict_fn)


if __name__ == "__main__":
    main()
