#!/usr/bin/env python3
"""train.py — E4: 4 成员集成，修正 E3 的两个问题。

E3 教训：(1) loss/N_MEMBERS 把数据梯度缩为 1/4，而 Adam coupled wd·w 不缩放
→ 有效正则×4，成员欠拟合（ep97 仍 0.19，终值 0.1616）；(2) wall-clock 退火
对 4× 慢的成员退火过早。本实验：
  - loss = 各成员 CE 之和（不除 K）→ 每成员的梯度/wd 耦合与 E2 单模型一致
  - 常数 LR 3e-4（E2 显示退火对 best 无贡献：best@ep118 时退火才刚开始；
    末端退火值 0.0932 ≈ 基线常数 LR 末端 0.0925）
  - 保留 EMA + best 追踪 + 每 epoch 评估；模型仍是基线 TextCNN ×4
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
N_MEMBERS = 4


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
    last_eval = -1.0
    lr = OPTIM["lr"]
    stop = False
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
        if steps == 0:
            break
        if stop or (now - last_eval) >= 0.06:
            last_eval = now
            with torch.no_grad():
                for ep_, sp_ in zip(ema_model.parameters(), ema.shadow):
                    ep_.copy_(sp_)
            vl_e, va_e = prepare.evaluate(ema_model, ids[va], labels[va],
                                          device)
            vl_r, va_r = prepare.evaluate(model, ids[va], labels[va], device)
            for vl, vacc, src, st in ((vl_e, va_e, "ema", ema.state()),
                                      (vl_r, va_r, "raw",
                                       [p.detach().clone() for p in params])):
                if vl < best["loss"]:
                    best = {"loss": vl, "acc": vacc, "src": src,
                            "epoch": epochs, "state": st}
            print(f"epoch {epochs}: ema val_loss={vl_e:.4f} raw={vl_r:.4f} "
                  f"lr={lr:.1e} ({now:.1f}s)", flush=True)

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
