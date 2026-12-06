#!/usr/bin/env python3
"""train.py — agent 唯一可以修改的文件（模型 / 优化器 / 训练循环全在这里）。

仿 karpathy/autoresearch：本文件是实验对象本身。每次实验 = 对本文件的一次
修改 + 在固定墙钟预算（prepare.TIME_BUDGET_SECONDS，禁改）下运行一次。

约束（由 prepare.py 固定，不得绕过）：
  - 数据与划分来自 prepare.load_all() / prepare.split()
  - 指标 = 最终 val_loss（prepare.evaluate 的口径），唯一 keep/discard 依据
  - 预算耗尽即停，禁止超时训练

当前版本 = E3：时间分片 K 成员集成（AD-6）+ 成员内压缩时间基 cosine（~12s）。
口径：最后一次 prepare.evaluate = 预算末集成模型（EN-6，与 eval_te.py 一致）。
输出最后一行 JSON：{"val_loss": ..., "val_acc": ..., "member_val_loss": [...], ...}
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

HIDDEN = {"emb_dim": 64, "n_filters": 50, "kernel_sizes": (3, 4, 5),
          "dropout": 0.5}
OPTIM = {"optimizer": "adam", "lr": 1e-3, "momentum": 0.9, "beta1": 0.9,
         "weight_decay": 0.0, "warmup_steps": 0, "clip": 0.0,
         "label_smoothing": 0.05}
BATCH_SIZE = 32
MEMBER_SPAN_S = 12.0     # 单成员退火跨度：≈5× 收敛时间（修 E2 的时间尺度失配）
RESERVE_S = 3.0          # 末尾留给集成评估与 JSON 的安全余量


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
    """K 成员 log-prob 平均（概率几何平均，CE 口径的标准集成）。"""

    def __init__(self, mods):
        super().__init__()
        self.mods = nn.ModuleList(mods)

    def forward(self, ids):
        return torch.stack([m(ids) for m in self.mods]).log_softmax(-1).mean(0)


def make_optimizer(params):
    if OPTIM["optimizer"] == "sgd":
        return torch.optim.SGD(params, lr=OPTIM["lr"],
                               momentum=OPTIM["momentum"],
                               weight_decay=OPTIM["weight_decay"])
    return torch.optim.Adam(params, lr=OPTIM["lr"],
                            betas=(OPTIM["beta1"], 0.999),
                            weight_decay=OPTIM["weight_decay"])

# ============================ 固定流程：预算内训练 + 评估 ====================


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
    n = len(Xtr)

    t0 = time.time()
    lossfn = nn.CrossEntropyLoss(label_smoothing=OPTIM["label_smoothing"])
    members, member_val = [], []
    total_epochs = total_steps = 0

    # 剩余预算能容纳多少个 MEMBER_SPAN_S 成员就训多少（时间分片，AD-6）
    k = 0
    while True:
        remaining = (prepare.TIME_BUDGET_SECONDS - RESERVE_S) - (time.time() - t0)
        if remaining < MEMBER_SPAN_S:
            break
        # 成员独立种子：初始化 / 混洗 / dropout mask 去相关
        torch.manual_seed(prepare.SEED + 1000 * k)
        np.random.seed(prepare.SEED + 1000 * k)
        model = Net(vocab_size).to(device)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = make_optimizer(params)

        t_k = time.time()
        epochs = steps = 0
        m_val = float("nan")
        while time.time() - t_k < MEMBER_SPAN_S:
            epochs += 1
            perm = torch.randperm(n, device=device)
            for b0 in range(0, n, BATCH_SIZE):
                if time.time() - t_k >= MEMBER_SPAN_S:
                    break
                steps += 1
                # 成员内压缩时间基 cosine：LR 在成员时间片内退火到 0
                frac = min(1.0, (time.time() - t_k) / MEMBER_SPAN_S)
                lr_t = OPTIM["lr"] * 0.5 * (1.0 + math.cos(math.pi * frac))
                if OPTIM["warmup_steps"] > 0 and steps <= OPTIM["warmup_steps"]:
                    lr_t *= steps / OPTIM["warmup_steps"]
                for g in opt.param_groups:
                    g["lr"] = lr_t
                sel = perm[b0:b0 + BATCH_SIZE]
                loss = lossfn(model(Xtr[sel]), ytr[sel])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if OPTIM["clip"] > 0:
                    torch.nn.utils.clip_grad_norm_(params, OPTIM["clip"])
                opt.step()
            m_val, m_acc = prepare.evaluate(model, ids[va], labels[va], device)
            if epochs <= 2 or epochs % 50 == 0:  # 打印节流，评估仍每 epoch
                print(f"[m{k:02d}] epoch {epochs}: val_loss={m_val:.4f} "
                      f"({time.time() - t0:.1f}s)", flush=True)
        members.append(model)
        member_val.append(m_val)
        total_epochs += epochs
        total_steps += steps
        print(f"[m{k:02d}] done: epochs={epochs} steps={steps} "
              f"val_loss={m_val:.4f} slice={time.time() - t_k:.1f}s", flush=True)
        k += 1

    ens = Ensemble(members).to(device)
    # 最后一次 evaluate = 口径成绩（end-of-budget 集成模型），eval_te.py 捕获同一模型
    val_loss, val_acc = prepare.evaluate(ens, ids[va], labels[va], device)
    print(json.dumps({
        "val_loss": round(val_loss, 6), "val_acc": round(val_acc, 4),
        "member_val_loss": [round(v, 4) for v in member_val],
        "epochs": total_epochs, "steps": total_steps, "members": len(members),
        "seconds": round(time.time() - t0, 1), "device": str(device)}))


if __name__ == "__main__":
    main()
