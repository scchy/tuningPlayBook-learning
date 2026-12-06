#!/usr/bin/env python3
"""train.py — E4: TextCNN 集成（成员多样化 + bagging + 每成员早停）。

在 E1（早停计分）基础上：预算内顺序训练 K 个多样化 TextCNN 成员
（不同核尺寸/容量/种子 + 90% 行 bagging），各自保留 val 最佳 checkpoint，
最终 ensemble = 各成员 log_softmax 的平均（几何平均），用 prepare.evaluate 计分。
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

import prepare

# ============================ 可调区（E4） ===================================

BATCH_SIZE = 32
LR, WD = 1e-3, 0.0
PATIENCE = 20           # 成员连续无改善 epoch 数 → 早停
MIN_IMPROVE = 1e-4
BAG_FRAC = 0.9          # 每成员随机抽 90% 训练行（bagging）
MIN_LAUNCH_LEFT = 10.0  # 剩余时间不足 10s 不再启动新成员

# 成员多样化：核尺寸 / 容量轮换（全部 max+mean 双池化，E3 证明其有效）
MEMBER_CFGS = [
    {"emb_dim": 128, "n_filters": 128, "kernel_sizes": (2, 3, 4, 5), "pool": "mean"},
    {"emb_dim": 96,  "n_filters": 96,  "kernel_sizes": (2, 3, 4, 5), "pool": "mean"},
    {"emb_dim": 128, "n_filters": 96,  "kernel_sizes": (3, 4, 5, 6), "pool": "mean"},
    {"emb_dim": 160, "n_filters": 64,  "kernel_sizes": (2, 3, 5),    "pool": "mean"},
    {"emb_dim": 96,  "n_filters": 128, "kernel_sizes": (2, 4, 5),    "pool": "mean"},
    {"emb_dim": 112, "n_filters": 80,  "kernel_sizes": (2, 3, 4),    "pool": "mean"},
]


class Net(nn.Module):
    """TextCNN（Kim 2014），可配置核尺寸与池化。"""

    def __init__(self, vocab_size, cfg):
        super().__init__()
        e, f, ks = cfg["emb_dim"], cfg["n_filters"], cfg["kernel_sizes"]
        self.pool = cfg["pool"]
        self.emb = nn.Embedding(vocab_size, e, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(e, f, k) for k in ks])
        mult = 2 if self.pool == "mean" else 1
        self.fc = nn.Linear(f * mult * len(ks), len(prepare.CATEGORIES))

    def forward(self, ids):
        x = self.emb(ids).transpose(1, 2)
        feats = []
        for c in self.convs:
            h = torch.relu(c(x))
            feats.append(h.max(dim=2).values)
            if self.pool == "mean":
                feats.append(h.mean(dim=2))
        return self.fc(torch.cat(feats, dim=1))


class Ensemble(nn.Module):
    """成员 log_softmax 平均（几何平均概率）。"""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, ids):
        lp = torch.stack([torch.log_softmax(m(ids), dim=-1) for m in self.members])
        return lp.logsumexp(0) - math.log(len(self.members))


# ============================ 固定流程：预算内训练 + 评估 ====================


def train_member(k, cfg, Xtr, ytr, Xva, yva, vocab_size, device, deadline):
    """训练一个成员到早停或 deadline，返回 (model, best_val_loss, epochs)。"""
    torch.manual_seed(prepare.SEED + 1009 * k + 7)
    model = Net(vocab_size, cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    lossfn = nn.CrossEntropyLoss()
    n = len(Xtr)
    sub = torch.randperm(n, device=device)[: int(n * BAG_FRAC)]  # bagging
    Xs, ys = Xtr[sub], ytr[sub]
    best = {"loss": float("inf"), "state": None, "epoch": 0}
    bad, ep = 0, 0
    while bad < PATIENCE and time.time() < deadline:
        ep += 1
        perm = torch.randperm(len(Xs), device=device)
        for b0 in range(0, len(Xs), BATCH_SIZE):
            if time.time() >= deadline:
                break
            sel = perm[b0:b0 + BATCH_SIZE]
            loss = lossfn(model(Xs[sel]), ys[sel])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        vl, _ = prepare.evaluate(model, Xva, yva, device)
        if vl < best["loss"] - MIN_IMPROVE:
            best = {"loss": vl, "epoch": ep,
                    "state": {a: b.detach().clone() for a, b in model.state_dict().items()}}
            bad = 0
        else:
            bad += 1
    model.load_state_dict(best["state"])
    return model, best["loss"], ep


def main():
    torch.manual_seed(prepare.SEED)
    np.random.seed(prepare.SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ids, labels, _, vocab_size = prepare.load_all()
    tr, va, te = prepare.split()
    Xtr = torch.from_numpy(ids[tr]).to(device)
    ytr = torch.from_numpy(labels[tr]).to(device)
    Xva, yva = ids[va], labels[va]

    t0 = time.time()
    budget = prepare.TIME_BUDGET_SECONDS
    members, member_log = [], []
    k = 0
    while k < len(MEMBER_CFGS):
        left = budget - (time.time() - t0)
        if left < MIN_LAUNCH_LEFT:
            break
        slice_t = left / (len(MEMBER_CFGS) - k)      # 剩余时间均分给剩余成员
        deadline = time.time() + slice_t
        m, bl, ep = train_member(k, MEMBER_CFGS[k], Xtr, ytr, Xva, yva,
                                 vocab_size, device, deadline)
        members.append(m)
        member_log.append((k, bl, ep, time.time() - t0))
        print(f"member {k} {MEMBER_CFGS[k]['kernel_sizes']}: best={bl:.4f} "
              f"epochs={ep} t={time.time() - t0:.1f}s", flush=True)
        k += 1

    ens = Ensemble(members)
    val_loss, val_acc = prepare.evaluate(ens, Xva, yva, device)
    print(f"[ensemble x{len(members)}] val_loss={val_loss:.4f} "
          f"val_acc={val_acc:.4f}")
    print(json.dumps({
        "val_loss": round(val_loss, 6), "val_acc": round(val_acc, 4),
        "members": len(members),
        "seconds": round(time.time() - t0, 1), "device": str(device)}))


if __name__ == "__main__":
    main()
