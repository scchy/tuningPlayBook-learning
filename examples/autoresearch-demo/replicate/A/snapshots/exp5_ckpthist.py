#!/usr/bin/env python3
"""train.py — E5: 时间检查点集成（强成员版）。

E3 配置（全量数据、无 bagging）顺序跑多条训练轨迹（不同种子，patience 自然
切换），每条轨迹保留 val 最优的 top-K checkpoint，最终 ensemble = 所有保留
checkpoint 的 log_softmax 平均。目标：不削弱成员的前提下做方差削减。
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

# ============================ 可调区（E5） ===================================

HIDDEN = {"emb_dim": 128, "n_filters": 128, "kernel_sizes": (2, 3, 4, 5),
          "dropout": 0.0}
LR, WD = 1e-3, 0.0
BATCH_SIZE = 32
K_CKPTS = 3             # 每条轨迹保留的 top-K checkpoint 数
PATIENCE = 30           # 轨迹连续无改善 epoch 数 → 换下一条轨迹
MIN_IMPROVE = 1e-4
MIN_LAUNCH_LEFT = 15.0  # 剩余不足 15s 不再开新轨迹


class Net(nn.Module):
    """TextCNN（Kim 2014）+ max/mean 双池化（E3 配置）。"""

    def __init__(self, vocab_size):
        super().__init__()
        e, f, ks = HIDDEN["emb_dim"], HIDDEN["n_filters"], HIDDEN["kernel_sizes"]
        self.emb = nn.Embedding(vocab_size, e, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(e, f, k) for k in ks])
        self.drop = nn.Dropout(HIDDEN["dropout"])
        self.fc = nn.Linear(f * 2 * len(ks), len(prepare.CATEGORIES))

    def forward(self, ids):
        x = self.emb(ids).transpose(1, 2)
        feats = []
        for c in self.convs:
            h = torch.relu(c(x))
            feats += [h.max(dim=2).values, h.mean(dim=2)]
        return self.fc(self.drop(torch.cat(feats, dim=1)))


class Ensemble(nn.Module):
    """成员 log_softmax 平均（几何平均概率）。"""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, ids):
        lp = torch.stack([torch.log_softmax(m(ids), dim=-1) for m in self.members])
        return lp.logsumexp(0) - math.log(len(self.members))


# ============================ 固定流程：预算内训练 + 评估 ====================


def train_trajectory(j, vocab_size, Xtr, ytr, Xva, yva, device, deadline):
    """跑一条训练轨迹，返回 top-K checkpoint 列表 [(val, state, epoch)]。"""
    torch.manual_seed(prepare.SEED + 31 * j + 5)
    model = Net(vocab_size).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    lossfn = nn.CrossEntropyLoss()
    n = len(Xtr)
    tops, best_seen, bad, ep = [], float("inf"), 0, 0
    while bad < PATIENCE and time.time() < deadline:
        ep += 1
        perm = torch.randperm(n, device=device)
        for b0 in range(0, n, BATCH_SIZE):
            if time.time() >= deadline:
                break
            sel = perm[b0:b0 + BATCH_SIZE]
            loss = lossfn(model(Xtr[sel]), ytr[sel])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        vl, _ = prepare.evaluate(model, Xva, yva, device)
        if len(tops) < K_CKPTS or vl < tops[-1][0]:
            tops.append((vl, {a: b.detach().clone() for a, b in model.state_dict().items()}, ep))
            tops.sort(key=lambda t: t[0])
            tops = tops[:K_CKPTS]
        if vl < best_seen - MIN_IMPROVE:
            best_seen, bad = vl, 0
        else:
            bad += 1
    return tops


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
    members, traj_log = [], []
    j = 0
    while True:
        left = budget - (time.time() - t0)
        if left < MIN_LAUNCH_LEFT:
            break
        tops = train_trajectory(j, vocab_size, Xtr, ytr, Xva, yva, device,
                                time.time() + left)   # 最后一条可用全部剩余
        for vl, state, ep in tops:
            m = Net(vocab_size).to(device)
            m.load_state_dict(state)
            members.append(m)
        traj_log.append((j, tops[0][0], [t[2] for t in tops], time.time() - t0))
        print(f"traj {j}: best={tops[0][0]:.4f} ckpt_epochs={[t[2] for t in tops]} "
              f"t={time.time() - t0:.1f}s", flush=True)
        j += 1

    ens = Ensemble(members)
    val_loss, val_acc = prepare.evaluate(ens, Xva, yva, device)
    print(f"[ckpt-ensemble x{len(members)}] val_loss={val_loss:.4f} "
          f"val_acc={val_acc:.4f}")
    print(json.dumps({
        "val_loss": round(val_loss, 6), "val_acc": round(val_acc, 4),
        "members": len(members), "trajectories": j,
        "seconds": round(time.time() - t0, 1), "device": str(device)}))


if __name__ == "__main__":
    main()
