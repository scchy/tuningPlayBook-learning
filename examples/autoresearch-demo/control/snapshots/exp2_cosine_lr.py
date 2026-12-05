#!/usr/bin/env python3
"""train.py — agent 唯一可以修改的文件（模型 / 优化器 / 训练循环全在这里）。

仿 karpathy/autoresearch：本文件是实验对象本身。每次实验 = 对本文件的一次
修改 + 在固定墙钟预算（prepare.TIME_BUDGET_SECONDS，禁改）下运行一次。

约束（由 prepare.py 固定，不得绕过）：
  - 数据与划分来自 prepare.load_all() / prepare.split()
  - 指标 = 最终 val_loss（prepare.evaluate 的口径），唯一 keep/discard 依据
  - 预算耗尽即停，禁止超时训练
"""
from __future__ import annotations

import copy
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

HIDDEN = {"emb_dim": 256, "n_filters": 128, "kernel_sizes": (2, 3, 4, 5),
          "dropout": 0.5, "emb_dropout": 0.10}
OPTIM = {"optimizer": "adamw", "lr": 3e-3, "beta1": 0.9,
         "weight_decay": 1e-3, "warmup_seconds": 1.5, "clip": 0.0,
         "cosine": True, "cosine_end_frac": 0.97}   # 预算的 97% 处退火到 ~0
BATCH_SIZE = 64
EVALS_PER_EPOCH = 2          # 每半个 epoch 评估一次（细化 early-stop 粒度）


class Net(nn.Module):
    """TextCNN（Kim 2014）加强版：spatial emb-dropout + concat 后 dropout。"""

    def __init__(self, vocab_size):
        super().__init__()
        e, f, ks = HIDDEN["emb_dim"], HIDDEN["n_filters"], HIDDEN["kernel_sizes"]
        self.emb = nn.Embedding(vocab_size, e, padding_idx=0)
        self.emb_drop = nn.Dropout2d(HIDDEN["emb_dropout"])   # 整条 emb 通道丢弃
        self.convs = nn.ModuleList([nn.Conv1d(e, f, k) for k in ks])
        self.drop = nn.Dropout(HIDDEN["dropout"])
        self.fc = nn.Linear(f * len(ks), len(prepare.CATEGORIES))

    def forward(self, ids):
        x = self.emb(ids).transpose(1, 2)          # B,E,L
        x = self.emb_drop(x)
        feats = [torch.relu(c(x)).max(dim=2).values for c in self.convs]
        return self.fc(self.drop(torch.cat(feats, dim=1)))


def make_optimizer(model):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "emb" in name or name.endswith(".bias"):
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [{"params": decay, "weight_decay": OPTIM["weight_decay"]},
              {"params": no_decay, "weight_decay": 0.0}]
    if OPTIM["optimizer"] == "adamw":
        return torch.optim.AdamW(groups, lr=OPTIM["lr"],
                                 betas=(OPTIM["beta1"], 0.999))
    return torch.optim.Adam(groups, lr=OPTIM["lr"],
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
    Xva, yva = ids[va], labels[va]

    model = Net(vocab_size).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = make_optimizer(model)
    lossfn = nn.CrossEntropyLoss()

    t0 = time.time()
    epochs, steps, evals = 0, 0, 0
    n = len(Xtr)
    eval_every = max(1, (n + BATCH_SIZE - 1) // BATCH_SIZE // EVALS_PER_EPOCH)
    best_loss, best_state = float("inf"), None
    while time.time() - t0 < prepare.TIME_BUDGET_SECONDS:   # 墙钟预算
        epochs += 1
        perm = torch.randperm(n, device=device)
        for b0 in range(0, n, BATCH_SIZE):
            t_now = time.time() - t0
            if t_now >= prepare.TIME_BUDGET_SECONDS:
                break
            steps += 1
            # 时间基 LR 调度：warmup -> 余弦退火到 ~0（在预算的 cosine_end_frac 处）
            frac = min(1.0, t_now / (prepare.TIME_BUDGET_SECONDS
                                     * OPTIM["cosine_end_frac"]))
            mult = 0.5 * (1.0 + np.cos(np.pi * frac))
            if OPTIM["warmup_seconds"] > 0:
                mult *= min(1.0, t_now / OPTIM["warmup_seconds"])
            lr_now = OPTIM["lr"] * mult
            for g in opt.param_groups:
                g["lr"] = lr_now
            sel = perm[b0:b0 + BATCH_SIZE]
            loss = lossfn(model(Xtr[sel]), ytr[sel])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if OPTIM["clip"] > 0:
                torch.nn.utils.clip_grad_norm_(params, OPTIM["clip"])
            opt.step()
            if steps % eval_every == 0:
                vl, va_acc = prepare.evaluate(model, Xva, yva, device)
                evals += 1
                if vl < best_loss:            # early-stop：保留历史最优权重
                    best_loss = vl
                    best_state = {k: v.detach().clone()
                                  for k, v in model.state_dict().items()}
                print(f"e{epochs} s{steps}: val_loss={vl:.4f} "
                      f"acc={va_acc:.4f} best={best_loss:.4f} "
                      f"({time.time() - t0:.1f}s)", flush=True)

    # 报告：载入历史最优权重，用 prepare.evaluate 复测一次作为最终成绩
    if best_state is not None:
        model.load_state_dict(best_state)
    val_loss, val_acc = prepare.evaluate(model, Xva, yva, device)
    print(json.dumps({
        "val_loss": round(val_loss, 6), "val_acc": round(val_acc, 4),
        "epochs": epochs, "steps": steps, "evals": evals,
        "seconds": round(time.time() - t0, 1), "device": str(device)}))


if __name__ == "__main__":
    main()
