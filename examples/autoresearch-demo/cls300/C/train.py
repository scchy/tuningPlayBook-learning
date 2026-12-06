#!/usr/bin/env python3
"""train.py — agent 唯一可以修改的文件（模型 / 优化器 / 训练循环全在这里）。

仿 karpathy/autoresearch：本文件是实验对象本身。每次实验 = 对本文件的一次
修改 + 在固定墙钟预算（prepare.TIME_BUDGET_SECONDS，禁改）下运行一次。

约束（由 prepare.py 固定，不得绕过）：
  - 数据与划分来自 prepare.load_all() / prepare.split()
  - 指标 = 最终 val_loss（prepare.evaluate 的口径），唯一 keep/discard 依据
  - 预算耗尽即停，禁止超时训练

当前版本 = E7：时间分片集成（承自 E3）+ **同容量核尺寸池轮换**（成员间去相关，
直击 E5/E6 诊断出的 binding constraint）。span/K 与 E3 完全一致。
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

DROPOUT = 0.5
MEMBER_SPAN_S = 12.0     # 单成员退火跨度（与 E3 一致）
# 同容量小架构变体池：不同感受野 → 误差去相关（E5/E6：相关性是集成瓶颈）
KERNEL_POOL = [(3, 4, 5), (2, 3, 4), (4, 5, 6)]
MEMBER_CONFIGS = [{"name": f"ks{''.join(map(str, ks))}", "emb_dim": 64,
                   "n_filters": 50, "kernel_sizes": ks, "span_s": MEMBER_SPAN_S}
                  for ks in KERNEL_POOL]
OPTIM = {"optimizer": "adam", "lr": 1e-3, "momentum": 0.9, "beta1": 0.9,
         "weight_decay": 0.0, "warmup_steps": 0, "clip": 0.0}
BATCH_SIZE = 32
RESERVE_S = 3.0          # 末尾留给集成评估与 JSON 的安全余量


class Net(nn.Module):
    """TextCNN（Kim 2014），按成员配置构建。"""

    def __init__(self, vocab_size, cfg):
        super().__init__()
        e, f, ks = cfg["emb_dim"], cfg["n_filters"], cfg["kernel_sizes"]
        self.emb = nn.Embedding(vocab_size, e, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(e, f, k) for k in ks])
        self.drop = nn.Dropout(DROPOUT)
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
    lossfn = nn.CrossEntropyLoss()
    members, member_val = [], []
    total_epochs = total_steps = 0

    # 剩余预算能容纳下一个成员的 span 就继续（时间分片，AD-6；核尺寸池轮换）
    k = 0
    while True:
        cfg = MEMBER_CONFIGS[k % len(MEMBER_CONFIGS)]
        remaining = (prepare.TIME_BUDGET_SECONDS - RESERVE_S) - (time.time() - t0)
        if remaining < cfg["span_s"]:
            break
        # 成员独立种子：初始化 / 混洗 / dropout mask 去相关
        torch.manual_seed(prepare.SEED + 1000 * k)
        np.random.seed(prepare.SEED + 1000 * k)
        model = Net(vocab_size, cfg).to(device)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = make_optimizer(params)

        t_k = time.time()
        epochs = steps = 0
        m_val = float("nan")
        while time.time() - t_k < cfg["span_s"]:
            epochs += 1
            perm = torch.randperm(n, device=device)
            for b0 in range(0, n, BATCH_SIZE):
                if time.time() - t_k >= cfg["span_s"]:
                    break
                steps += 1
                # 成员内压缩时间基 cosine：LR 在成员时间片内退火到 0
                frac = min(1.0, (time.time() - t_k) / cfg["span_s"])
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
                print(f"[m{k:02d}/{cfg['name']}] epoch {epochs}: "
                      f"val_loss={m_val:.4f} ({time.time() - t0:.1f}s)", flush=True)
        members.append(model)
        member_val.append(m_val)
        total_epochs += epochs
        total_steps += steps
        print(f"[m{k:02d}/{cfg['name']}] done: epochs={epochs} steps={steps} "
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
