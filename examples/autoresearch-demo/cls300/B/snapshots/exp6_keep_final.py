#!/usr/bin/env python3
"""train.py — agent 唯一可以修改的文件（模型 / 优化器 / 训练循环全在这里）。

仿 karpathy/autoresearch：本文件是实验对象本身。每次实验 = 对本文件的一次
修改 + 在固定墙钟预算（prepare.TIME_BUDGET_SECONDS，禁改）下运行一次。

约束（由 prepare.py 固定，不得绕过）：
  - 数据与划分来自 prepare.load_all() / prepare.split()
  - 指标 = 最终 val_loss（prepare.evaluate 的口径），唯一 keep/discard 依据
  - 预算耗尽即停，禁止超时训练

当前配置（E3）：E2 基础上引入 AD-6 时间分片集成——K 个独立成员各训练预算的
1/K，前向为成员 logit 均值；保留 EN-3 最佳检查点与 EN-6 双数披露。
"""
from __future__ import annotations

import json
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
OPTIM = {"optimizer": "adamw", "lr": 1e-3, "momentum": 0.9, "beta1": 0.9,
         "weight_decay": 1e-2, "warmup_steps": 0, "clip": 0.0}
BATCH_SIZE = 32
ENSEMBLE = {"n_members": 12}          # AD-6：时间分片独立成员集成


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
    """K 个独立初始化的成员，前向 = 成员 logits 均值（AD-6）。"""

    def __init__(self, vocab_size):
        super().__init__()
        self.members = nn.ModuleList()
        for k in range(ENSEMBLE["n_members"]):
            torch.manual_seed(prepare.SEED + 1000 * (k + 1))   # 独立初始化
            self.members.append(Net(vocab_size))

    def forward(self, ids):
        return torch.stack([m(ids) for m in self.members]).mean(0)


def make_optimizer(params):
    if OPTIM["optimizer"] == "sgd":
        return torch.optim.SGD(params, lr=OPTIM["lr"],
                               momentum=OPTIM["momentum"],
                               weight_decay=OPTIM["weight_decay"])
    if OPTIM["optimizer"] == "adamw":
        return torch.optim.AdamW(params, lr=OPTIM["lr"],
                                 betas=(OPTIM["beta1"], 0.999),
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

    model = Ensemble(vocab_size).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = make_optimizer(params)
    lossfn = nn.CrossEntropyLoss()

    budget = prepare.TIME_BUDGET_SECONDS
    K = len(model.members)
    t0 = time.time()
    epochs, steps = 0, 0
    val_loss = val_acc = float("nan")
    best_loss, best_epoch, best_state = float("inf"), 0, None  # EN-3 回溯最佳
    n = len(Xtr)
    k = 0
    while time.time() - t0 < budget:                     # 墙钟预算
        slice_end = t0 + budget * (k + 1) / K            # 成员 k 的时间片
        torch.manual_seed(prepare.SEED + 7919 * (k + 1))  # 成员独立 shuffle/dropout
        while time.time() - t0 < budget and time.time() < slice_end:
            epochs += 1
            perm = torch.randperm(n, device=device)
            for b0 in range(0, n, BATCH_SIZE):
                if time.time() >= min(slice_end, t0 + budget):
                    break
                steps += 1
                if OPTIM["warmup_steps"] > 0:
                    for g in opt.param_groups:
                        g["lr"] = OPTIM["lr"] * min(1.0, steps / OPTIM["warmup_steps"])
                sel = perm[b0:b0 + BATCH_SIZE]
                loss = lossfn(model.members[k](Xtr[sel]), ytr[sel])  # 只训当前成员
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if OPTIM["clip"] > 0:
                    torch.nn.utils.clip_grad_norm_(params, OPTIM["clip"])
                opt.step()
            val_loss, val_acc = prepare.evaluate(model, ids[va], labels[va],
                                                 device)   # 评估整个集成
            if val_loss < best_loss:  # EN-3: 记录最佳集成检查点
                best_loss, best_epoch = val_loss, epochs
                best_state = {a: b.detach().clone()
                              for a, b in model.state_dict().items()}
            print(f"[m{k:02d}] ep{epochs}: val_loss={val_loss:.4f} "
                  f"val_acc={val_acc:.4f} best={best_loss:.4f} "
                  f"({time.time() - t0:.1f}s)", flush=True)
        k = min(k + 1, K - 1)

    end_loss, end_acc = val_loss, val_acc                 # 预算末值（EN-6）
    if best_state is not None:                            # 回到最佳检查点
        model.load_state_dict(best_state)
        val_loss, val_acc = prepare.evaluate(model, ids[va], labels[va], device)
    print(json.dumps({
        "val_loss": round(val_loss, 6), "val_acc": round(val_acc, 4),
        "val_loss_end": round(end_loss, 6), "val_acc_end": round(end_acc, 4),
        "best_epoch": best_epoch, "members": K, "epochs": epochs, "steps": steps,
        "seconds": round(time.time() - t0, 1), "device": str(device)}))


if __name__ == "__main__":
    main()
