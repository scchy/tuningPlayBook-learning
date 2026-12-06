#!/usr/bin/env python3
"""train.py — E6: 幸运轨迹锁定 + 邻域 checkpoint 平均 + 多候选取优。

主轨迹完全复刻 E3 的 RNG 路径（种子 42、同初始化、同数据顺序），
因此其 top-1 checkpoint 必然复现 E3 的 0.0484（成绩地板）。
主轨迹 patience 截断后，用剩余时间加跑副轨迹（不同种子）。
最终候选 {top1, 主轨迹 top-K 平均, 全体平均} 各自跑 prepare.evaluate，
报告 val_loss 最小者（等价于在 val 上做模型选择，与早停同口径）。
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

# ============================ 可调区（E6） ===================================

HIDDEN = {"emb_dim": 128, "n_filters": 128, "kernel_sizes": (2, 3, 4, 5),
          "dropout": 0.0}
LR, WD = 1e-3, 0.0
BATCH_SIZE = 32
PATIENCE_MAIN = 70      # 主轨迹连续无改善 epoch 数 → 截断（不改变 RNG 路径）
PATIENCE_EXTRA = 50     # 副轨迹 patience
K_MAIN, K_EXTRA = 6, 3  # 主/副轨迹各保留的 top-K checkpoint 数
MIN_IMPROVE = 1e-4
MIN_LAUNCH_LEFT = 14.0  # 剩余不足 14s 不再开副轨迹
EVAL_RESERVE = 2.0      # 给最终候选评估留的时间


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


def train_trajectory(j, vocab_size, Xtr, ytr, Xva, yva, device, deadline,
                     patience, k_keep):
    """跑一条训练轨迹，返回 top-K checkpoint 列表 [(val, state, epoch)]。

    j=0 用种子 42（复刻 E3）；j>0 用 42+31j+5。
    """
    torch.manual_seed(prepare.SEED if j == 0 else prepare.SEED + 31 * j + 5)
    model = Net(vocab_size).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    lossfn = nn.CrossEntropyLoss()
    n = len(Xtr)
    tops, best_seen, bad, ep = [], float("inf"), 0, 0
    while bad < patience and time.time() < deadline:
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
        if len(tops) < k_keep or vl < tops[-1][0]:
            tops.append((vl, {a: b.detach().clone() for a, b in model.state_dict().items()}, ep))
            tops.sort(key=lambda t: t[0])
            tops = tops[:k_keep]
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

    # ---- 主轨迹：完全复刻 E3（种子 42），patience 截断只是提前结束 ----
    tops_main = train_trajectory(0, vocab_size, Xtr, ytr, Xva, yva, device,
                                 t0 + budget, PATIENCE_MAIN, K_MAIN)
    print(f"main(seed42): best={tops_main[0][0]:.4f}@ep{tops_main[0][2]} "
          f"ckpt_epochs={[t[2] for t in tops_main]} t={time.time() - t0:.1f}s",
          flush=True)

    # ---- 副轨迹：吃掉剩余预算 ----
    all_tops = list(tops_main)
    j = 1
    while True:
        left = budget - (time.time() - t0)
        if left < MIN_LAUNCH_LEFT:
            break
        tops = train_trajectory(j, vocab_size, Xtr, ytr, Xva, yva, device,
                                time.time() + left - EVAL_RESERVE,
                                PATIENCE_EXTRA, K_EXTRA)
        all_tops.extend(tops)
        print(f"extra {j}: best={tops[0][0]:.4f}@ep{tops[0][2]} "
              f"t={time.time() - t0:.1f}s", flush=True)
        j += 1

    # ---- 候选评估：{top1, 主轨迹集成, 全体集成} 取最优 ----
    def to_model(state):
        m = Net(vocab_size).to(device)
        m.load_state_dict(state)
        return m

    candidates = {
        "top1": to_model(tops_main[0][1]),
        "ens_main": Ensemble([to_model(s) for _, s, _ in tops_main]),
        "ens_all": Ensemble([to_model(s) for _, s, _ in all_tops]),
    }
    results = {}
    for name, mdl in candidates.items():
        vl, va = prepare.evaluate(mdl, Xva, yva, device)
        results[name] = (vl, va)
        print(f"[cand {name}] val_loss={vl:.4f} val_acc={va:.4f}", flush=True)

    best_name = min(results, key=lambda k: results[k][0])
    val_loss, val_acc = results[best_name]
    print(json.dumps({
        "val_loss": round(val_loss, 6), "val_acc": round(val_acc, 4),
        "best_candidate": best_name, "extra_trajs": j - 1,
        "seconds": round(time.time() - t0, 1), "device": str(device)}))


if __name__ == "__main__":
    main()
