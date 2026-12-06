#!/usr/bin/env python3
"""train.py — agent 唯一可以修改的文件（模型 / 优化器 / 训练循环全在这里）。

约束（由 prepare.py 固定，不得绕过）：
  - 数据与划分来自 prepare.load_all() / prepare.split()（只用 train 划分训练）
  - 指标 = val_loss（prepare.evaluate 的口径），唯一 keep/discard 依据
  - 预算耗尽即停，禁止超时训练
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

CFG = {
    # 模型（TextCNN 加大容量 + 正则）
    "emb_dim": 128, "n_filters": 128, "kernel_sizes": (2, 3, 4, 5), "dropout": 0.3,
    # 优化
    "lr": 1e-3, "weight_decay": 1e-4, "label_smooth": 0.10,
    "batch_size": 64,
    # 循环
    "cosine": True,            # 基于墙钟的 cosine：lr 随预算进度衰减到 0
    "evals_per_epoch": 2,      # 每个 epoch 评估 2 次，跟踪最佳检查点
    "report": "best",          # 汇报最佳检查点的 val_loss（早停式选择）
}
BATCH_SIZE = CFG["batch_size"]


class Net(nn.Module):
    """TextCNN（Kim 2014）。"""

    def __init__(self, vocab_size):
        super().__init__()
        e, f, ks = CFG["emb_dim"], CFG["n_filters"], CFG["kernel_sizes"]
        self.emb = nn.Embedding(vocab_size, e, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(e, f, k) for k in ks])
        self.drop = nn.Dropout(CFG["dropout"])
        self.fc = nn.Linear(f * len(ks), len(prepare.CATEGORIES))

    def forward(self, ids):
        x = self.emb(ids).transpose(1, 2)
        feats = [torch.relu(c(x)).max(dim=2).values for c in self.convs]
        return self.fc(self.drop(torch.cat(feats, dim=1)))


def make_optimizer(params):
    return torch.optim.Adam(params, lr=CFG["lr"],
                            weight_decay=CFG["weight_decay"])

# ============================ 固定流程：预算内训练 + 评估 ====================


def main():
    torch.manual_seed(prepare.SEED)
    np.random.seed(prepare.SEED)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ids, labels, _, vocab_size = prepare.load_all()
    tr, va, te = prepare.split()
    Xtr = torch.from_numpy(ids[tr]).to(device)
    ytr = torch.from_numpy(labels[tr]).to(device)
    Xva, yva = ids[va], labels[va]

    model = Net(vocab_size).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = make_optimizer(params)
    lossfn = nn.CrossEntropyLoss(label_smoothing=CFG["label_smooth"])

    T = prepare.TIME_BUDGET_SECONDS
    t0 = time.time()
    epochs, steps = 0, 0
    n = len(Xtr)
    steps_per_epoch = (n + BATCH_SIZE - 1) // BATCH_SIZE
    eval_every = max(1, steps_per_epoch // CFG["evals_per_epoch"])
    best_loss, best_acc, best_state, best_at = float("inf"), float("nan"), None, ""
    last_loss, last_acc = float("nan"), float("nan")

    def run_eval(tag):
        nonlocal best_loss, best_acc, best_state, best_at, last_loss, last_acc
        vl, va_ = prepare.evaluate(model, Xva, yva, device)
        last_loss, last_acc = vl, va_
        if vl < best_loss:
            best_loss, best_acc, best_at = vl, va_, tag
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        return vl, va_

    while time.time() - t0 < T:                            # 墙钟预算
        epochs += 1
        perm = torch.randperm(n, device=device)
        for b0 in range(0, n, BATCH_SIZE):
            if time.time() - t0 >= T:
                break
            if CFG["cosine"]:
                frac = min(1.0, (time.time() - t0) / T)
                lr = CFG["lr"] * 0.5 * (1.0 + math.cos(math.pi * frac))
                for g in opt.param_groups:
                    g["lr"] = lr
            sel = perm[b0:b0 + BATCH_SIZE]
            loss = lossfn(model(Xtr[sel]), ytr[sel])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            steps += 1
            if steps % eval_every == 0 and time.time() - t0 < T:
                run_eval(f"ep{epochs} st{steps} {time.time()-t0:.1f}s")
                print(f"  ep{epochs} st{steps}: val_loss={last_loss:.4f} "
                      f"val_acc={last_acc:.4f} (best={best_loss:.4f} @ {best_at})",
                      flush=True)

    if best_state is None:                                 # 兜底：模型太慢没评过
        run_eval("final")
    model.load_state_dict(best_state)                      # 恢复最佳检查点
    print(json.dumps({
        "val_loss": round(best_loss, 6), "val_acc": round(best_acc, 4),
        "val_loss_last": round(last_loss, 6),
        "epochs": epochs, "steps": steps,
        "seconds": round(time.time() - t0, 1), "device": str(device)}))


if __name__ == "__main__":
    main()
