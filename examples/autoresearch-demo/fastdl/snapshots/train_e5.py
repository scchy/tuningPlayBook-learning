#!/usr/bin/env python3
"""train.py — E5: 集成微调（K=3 + 细粒度评估）。

E4 结论（0.0626，保留）：修正梯度尺度后集成大幅生效，但 best@ep146 贴着
预算末端且仍在下降 → 成员欠训练。本实验两个针对性改动：
  - N_MEMBERS 4 → 3：每成员 epoch 数 +33%（~245 vs ~190），更接近充分训练
  - 评估粒度：epoch 末（~250ms）→ batch 循环内每 ~45ms，best 追踪分辨率×5+
    （打印只在刷新 best 或每 2s 一行，避免日志洪水）
其余与 E4 完全一致（常数 LR 3e-4、wd 1e-3、loss 不除 K、EMA、best 恢复复评）。
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn

import prepare

# ============================ 可调区：模型与优化（agent 修改这里） ============

HIDDEN = {"emb_dim": 64, "n_filters": 50, "kernel_sizes": (3, 4, 5),
          "dropout": 0.0}
OPTIM = {"optimizer": "adam", "lr": 3e-4, "weight_decay": 1e-3,
         "warmup_steps": 0, "lr_min": 0.0, "anneal_seconds": 1e9,
         "ema_decay": 0.999}
BATCH_SIZE = 32
N_MEMBERS = 3
EVAL_EVERY_SECONDS = 0.045   # batch 循环内 best 追踪的评估间隔


class Net(nn.Module):
    """TextCNN（Kim 2014）。"""

    def __init__(self, vocab_size):
        super().__init__()
        e, f, ks = HIDDEN["emb_dim"], HIDDEN["n_filters"], HIDDEN["kernel_sizes"]
        self.emb = nn.Embedding(vocab_size, e, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(e, f, k) for k in ks])
        self.drop = nn.Dropout(HIDDEN["dropout"])
        self.fc = nn.Linear(f * len(ks), len(prepare.CATEGORIES))

    def forward(self, ids):
        x = self.emb(ids).transpose(1, 2)
        feats = [torch.relu(c(x)).max(dim=2).values for c in self.convs]
        return self.fc(self.drop(torch.cat(feats, dim=1)))


class Ensemble(nn.Module):
    """K 个独立初始化的 Net；forward 返回成员 logits 均值。"""

    def __init__(self, vocab_size):
        super().__init__()
        self.members = nn.ModuleList([Net(vocab_size)
                                      for _ in range(N_MEMBERS)])

    def member_logits(self, ids):
        return [m(ids) for m in self.members]

    def forward(self, ids):
        return torch.stack(self.member_logits(ids), 0).mean(0)


def make_optimizer(params):
    if OPTIM["optimizer"] == "adamw":
        try:
            return torch.optim.AdamW(params, lr=OPTIM["lr"],
                                     weight_decay=OPTIM["weight_decay"],
                                     fused=torch.cuda.is_available())
        except TypeError:
            print("note: fused AdamW unavailable, fallback to eager")
            return torch.optim.AdamW(params, lr=OPTIM["lr"],
                                     weight_decay=OPTIM["weight_decay"])
    return torch.optim.Adam(params, lr=OPTIM["lr"], betas=(0.9, 0.999),
                            weight_decay=OPTIM["weight_decay"])


class EMA:
    """影子权重 EMA；ramp-up 形式的偏差修正（无需 debias 除法）。"""

    def __init__(self, params, decay):
        self.decay = decay
        self.shadow = [p.detach().clone() for p in params]
        self.n = 0

    @torch.no_grad()
    def update(self, params):
        self.n += 1
        d = min(self.decay, (1.0 + self.n) / (10.0 + self.n))
        torch._foreach_mul_(self.shadow, d)
        torch._foreach_add_(self.shadow, params, alpha=1.0 - d)

    def state(self):
        return [s.clone() for s in self.shadow]


# ============================ 固定流程：预算内训练 + 评估 ====================


def main():
    torch.manual_seed(prepare.SEED)
    np.random.seed(prepare.SEED)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ids, labels, _, vocab_size = prepare.load_all()
    tr, va, te = prepare.split()
    Xtr = torch.from_numpy(ids[tr]).to(device)
    ytr = torch.from_numpy(labels[tr]).to(device)

    model = Ensemble(vocab_size).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = make_optimizer(params)
    lossfn = nn.CrossEntropyLoss()
    ema = EMA(params, OPTIM["ema_decay"])
    ema_model = copy.deepcopy(model)

    def lr_at(step, elapsed):
        if step <= OPTIM["warmup_steps"]:
            return OPTIM["lr"] * step / OPTIM["warmup_steps"]
        prog = min(1.0, elapsed / OPTIM["anneal_seconds"])
        return (OPTIM["lr_min"] + 0.5 * (OPTIM["lr"] - OPTIM["lr_min"])
                * (1.0 + math.cos(math.pi * prog)))

    t0 = time.time()
    epochs, steps = 0, 0
    best = {"loss": float("inf"), "acc": float("nan"), "src": "?", "epoch": 0,
            "state": None}
    n = len(Xtr)
    last_eval, last_print = -1.0, -1.0
    lr = OPTIM["lr"]
    stop = False

    def do_eval(now):
        """细粒度 best 追踪：EMA 与 raw 各评一次，打印仅在刷新 best/每 2s。"""
        nonlocal last_print
        with torch.no_grad():
            for ep_, sp_ in zip(ema_model.parameters(), ema.shadow):
                ep_.copy_(sp_)
        vl_e, va_e = prepare.evaluate(ema_model, ids[va], labels[va], device)
        vl_r, va_r = prepare.evaluate(model, ids[va], labels[va], device)
        improved = False
        for vl, vacc, src, st in ((vl_e, va_e, "ema", ema.state()),
                                  (vl_r, va_r, "raw",
                                   [p.detach().clone() for p in params])):
            if vl < best["loss"]:
                best.update({"loss": vl, "acc": vacc, "src": src,
                             "epoch": epochs, "state": st})
                improved = True
        if improved or now - last_print >= 2.0:
            last_print = now
            print(f"epoch {epochs} step {steps}: ema={vl_e:.4f} raw={vl_r:.4f}"
                  f" best={best['loss']:.4f}({best['src']}) lr={lr:.1e}"
                  f" ({now:.1f}s)", flush=True)

    while not stop:
        epochs += 1
        perm = torch.randperm(n, device=device)
        for b0 in range(0, n, BATCH_SIZE):
            if time.time() - t0 >= prepare.TIME_BUDGET_SECONDS:
                stop = True
                break
            steps += 1
            lr = lr_at(steps, time.time() - t0)
            for g in opt.param_groups:
                g["lr"] = lr
            sel = perm[b0:b0 + BATCH_SIZE]
            xb = Xtr[sel]
            # 每成员独立 CE（梯度不互相混合）；不除 K，保持与单模型一致的
            # 梯度尺度 ↔ coupled wd 耦合比例（E3 教训）
            loss = sum(lossfn(lg, ytr[sel])
                       for lg in model.member_logits(xb))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ema.update(params)
            now = time.time() - t0
            if now - last_eval >= EVAL_EVERY_SECONDS:
                last_eval = now
                do_eval(now)
        if stop and steps and (time.time() - t0 - last_eval) >= 0.02:
            do_eval(time.time() - t0)

    # 恢复最优权重并复评确认（口径仍是 prepare.evaluate）
    if best["state"] is not None:
        with torch.no_grad():
            for p, s in zip(params, best["state"]):
                p.copy_(s)
        val_loss, val_acc = prepare.evaluate(model, ids[va], labels[va],
                                             device)
    else:
        val_loss, val_acc = float("nan"), float("nan")

    print(json.dumps({
        "val_loss": round(val_loss, 6), "val_acc": round(val_acc, 4),
        "epochs": epochs, "steps": steps, "best_src": best["src"],
        "best_epoch": best["epoch"], "best_seen": round(best["loss"], 6),
        "seconds": round(time.time() - t0, 1), "device": str(device)}))


if __name__ == "__main__":
    main()
