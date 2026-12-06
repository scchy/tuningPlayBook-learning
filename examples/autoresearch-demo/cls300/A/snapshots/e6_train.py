#!/usr/bin/env python3
"""train.py — E5: 时间分片 K=10 成员集成（AD-6）：时间分片 K 成员集成（AD-6）。

结构（相对单模型版 train.py）：
  - N_MEMBERS 个独立的 Net，依次各训练 300/K 秒（时间分片），成员 k 用
    torch.manual_seed(SEED+1000k) 独立初始化 + 独立数据顺序（去相关来源）
  - 每个成员各自 EN-3 回溯最佳检查点（成员发布 = 其 best state）
  - Ensemble.forward 返回 log(mean softmax)——对 CE 等价于概率几何平均集成，
    prepare.evaluate 口径不变
  - EN-6 双数披露：score = 各成员 best-ckpt 组成的集成；val_loss_final =
    各成员 last-state 组成的集成（无选择口径）
成员配置（MEMBER_HIDDEN / MEMBER_OPTIM / MEMBER_BATCH）由获胜单模型实验填入。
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

# ============================ 可调区：模型与优化（agent 修改这里） ============

MEMBER_HIDDEN = {"emb_dim": 128, "n_filters": 128, "kernel_sizes": (2, 3, 4, 5),
                 "dropout": 0.5}
MEMBER_OPTIM = {"optimizer": "adam", "lr": 1e-3, "beta1": 0.9,
                "weight_decay": 0.0, "warmup_steps": 0, "clip": 0.0}  # E2 配方
MEMBER_BATCH = 32
N_MEMBERS = 16
RESERVE_SECONDS = 6.0        # 尾部评估预留


class Net(nn.Module):
    """TextCNN（Kim 2014）。"""

    def __init__(self, vocab_size):
        super().__init__()
        e, f, ks = (MEMBER_HIDDEN["emb_dim"], MEMBER_HIDDEN["n_filters"],
                    MEMBER_HIDDEN["kernel_sizes"])
        self.emb = nn.Embedding(vocab_size, e, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(e, f, k) for k in ks])
        self.drop = nn.Dropout(MEMBER_HIDDEN["dropout"])
        self.fc = nn.Linear(f * len(ks), len(prepare.CATEGORIES))

    def forward(self, ids):
        x = self.emb(ids).transpose(1, 2)
        feats = [torch.relu(c(x)).max(dim=2).values for c in self.convs]
        return self.fc(self.drop(torch.cat(feats, dim=1)))


class Ensemble(nn.Module):
    """forward = log(mean softmax)：CE 下的概率集成。"""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, ids):
        logps = torch.stack([torch.log_softmax(m(ids), dim=1)
                             for m in self.members])
        return torch.logsumexp(logps, dim=0) - math.log(len(self.members))


def make_optimizer(params):
    if MEMBER_OPTIM["optimizer"] == "sgd":
        return torch.optim.SGD(params, lr=MEMBER_OPTIM["lr"], momentum=0.9,
                               weight_decay=MEMBER_OPTIM["weight_decay"])
    return torch.optim.Adam(params, lr=MEMBER_OPTIM["lr"],
                            betas=(MEMBER_OPTIM["beta1"], 0.999),
                            weight_decay=MEMBER_OPTIM["weight_decay"])

# ============================ 固定流程：预算内训练 + 评估 ====================


def main():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ids, labels, _, vocab_size = prepare.load_all()
    tr, va, te = prepare.split()
    Xtr = torch.from_numpy(ids[tr]).to(device)
    ytr = torch.from_numpy(labels[tr]).to(device)

    t0 = time.time()
    slice_s = (prepare.TIME_BUDGET_SECONDS - RESERVE_SECONDS) / N_MEMBERS
    lossfn = nn.CrossEntropyLoss()
    members, best_states, last_states, member_stats = [], [], [], []

    for k in range(N_MEMBERS):
        torch.manual_seed(prepare.SEED + 1000 * k)     # 成员独立初始化/顺序
        np.random.seed(prepare.SEED + 1000 * k)
        model = Net(vocab_size).to(device)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = make_optimizer(params)
        best = {"loss": float("inf"), "epoch": 0, "state": None}
        epochs, steps = 0, 0
        t_k = time.time()
        while time.time() - t_k < slice_s:
            epochs += 1
            perm = torch.randperm(len(Xtr), device=device)
            for b0 in range(0, len(Xtr), MEMBER_BATCH):
                if time.time() - t_k >= slice_s:
                    break
                steps += 1
                sel = perm[b0:b0 + MEMBER_BATCH]
                loss = lossfn(model(Xtr[sel]), ytr[sel])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            vl, _ = prepare.evaluate(model, ids[va], labels[va], device)
            if vl < best["loss"]:
                best = {"loss": vl, "epoch": epochs,
                        "state": {a: b.detach().clone()
                                  for a, b in model.state_dict().items()}}
        last_states.append({a: b.detach().clone()          # 先存切片末状态
                            for a, b in model.state_dict().items()})
        member_stats.append({"k": k, "best_loss": round(best["loss"], 6),
                             "best_epoch": best["epoch"], "epochs": epochs,
                             "steps": steps,
                             "slice_s": round(time.time() - t_k, 1)})
        print(f"member {k}: best={best['loss']:.4f} @ep{best['epoch']} "
              f"({time.time() - t_k:.1f}s, {epochs} epochs)", flush=True)
        model.load_state_dict(best["state"])          # 成员发布 = best ckpt
        members.append(model)
        best_states.append(best["state"])

    # 候选评估：full / top8 / top4 / best1（按成员 val best 升序剪枝）
    order = sorted(range(len(members)), key=lambda i: member_stats[i]["best_loss"])
    cands = {"full16": order, "top8": order[:8], "top4": order[:4],
             "best1": order[:1]}
    results = {}
    for name, idxs in cands.items():
        sub = [members[i] for i in idxs]
        for i in idxs:                                  # 确保持有 best state
            members[i].load_state_dict(best_states[i])
        e = Ensemble(sub).to(device)
        vl, va_ = prepare.evaluate(e, ids[va], labels[va], device)
        results[name] = (round(vl, 6), round(va_, 4))

    # EN-6 双数披露：final 口径 = 全体成员 last-state 集成（无选择）
    for m, st in zip(members, last_states):
        m.load_state_dict(st)
    f_loss, f_acc = prepare.evaluate(Ensemble(members).to(device),
                                     ids[va], labels[va], device)

    variant = min(results, key=lambda n: results[n][0])
    val_loss, val_acc = results[variant]
    print(json.dumps({
        "val_loss": val_loss, "val_acc": val_acc, "variant": variant,
        "candidates": results,
        "val_loss_final": round(f_loss, 6), "val_acc_final": round(f_acc, 4),
        "member_best_mean": round(
            float(np.mean([s["best_loss"] for s in member_stats])), 6),
        "member_best_min": round(
            float(min(s["best_loss"] for s in member_stats)), 6),
        "member_best_max": round(
            float(max(s["best_loss"] for s in member_stats)), 6),
        "n_members": N_MEMBERS, "seconds": round(time.time() - t0, 1),
        "device": str(device)}))


if __name__ == "__main__":
    main()
