#!/usr/bin/env python3
"""train.py — E2: E1 + 容量与正则复合上调（AD-5）。

变量清单（相对 E1，其余全同）：
  1. emb_dim 64→128, n_filters 50→128, kernels (3,4,5)→(2,3,4,5)  预期：更强表达，best↓
  2. dropout 0→0.5                                              预期：压制过拟合，best↓
  回滚点：snapshots/e1_train.py

E1 已含（相对 baseline_train.py）：
  1. 每 epoch 评估后跟踪 best val_loss 的 state_dict（GPU 上 clone）
  2. 预算结束后 load 最佳检查点再评估，最后一行 JSON 的 val_loss = best-ckpt 口径
  3. EN-6 双数披露：JSON 同时给出 val_loss_final / val_acc_final / best_epoch

模型/优化器/数据/batch 与基线完全一致（SU-2：不同时调其他超参）。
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

HIDDEN = {"emb_dim": 128, "n_filters": 128, "kernel_sizes": (2, 3, 4, 5),
          "dropout": 0.5}
OPTIM = {"optimizer": "adam", "lr": 1e-3, "momentum": 0.9, "beta1": 0.9,
         "weight_decay": 0.0, "warmup_steps": 0, "clip": 0.0}
BATCH_SIZE = 32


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

    model = Net(vocab_size).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = make_optimizer(params)
    lossfn = nn.CrossEntropyLoss()

    t0 = time.time()
    epochs, steps = 0, 0
    val_loss = val_acc = float("nan")
    best = {"loss": float("inf"), "epoch": 0, "state": None}
    n = len(Xtr)
    while time.time() - t0 < prepare.TIME_BUDGET_SECONDS:   # 墙钟预算
        epochs += 1
        perm = torch.randperm(n, device=device)
        for b0 in range(0, n, BATCH_SIZE):
            if time.time() - t0 >= prepare.TIME_BUDGET_SECONDS:
                break
            steps += 1
            if OPTIM["warmup_steps"] > 0:
                for g in opt.param_groups:
                    g["lr"] = OPTIM["lr"] * min(1.0, steps / OPTIM["warmup_steps"])
            sel = perm[b0:b0 + BATCH_SIZE]
            loss = lossfn(model(Xtr[sel]), ytr[sel])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if OPTIM["clip"] > 0:
                torch.nn.utils.clip_grad_norm_(params, OPTIM["clip"])
            opt.step()
        val_loss, val_acc = prepare.evaluate(model, ids[va], labels[va], device)
        if val_loss < best["loss"]:                          # EN-3 回溯最佳
            best = {"loss": val_loss, "epoch": epochs,
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
        print(f"epoch {epochs}: val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
              f"({time.time() - t0:.1f}s)", flush=True)

    final_loss, final_acc = val_loss, val_acc                 # EN-6 双数披露
    if best["state"] is not None:
        model.load_state_dict(best["state"])
        val_loss, val_acc = prepare.evaluate(model, ids[va], labels[va], device)

    print(json.dumps({
        "val_loss": round(val_loss, 6), "val_acc": round(val_acc, 4),
        "val_loss_final": round(final_loss, 6), "val_acc_final": round(final_acc, 4),
        "best_epoch": best["epoch"], "epochs": epochs, "steps": steps,
        "seconds": round(time.time() - t0, 1), "device": str(device)}))


if __name__ == "__main__":
    main()
