#!/usr/bin/env python3
"""train.py — agent 唯一可以修改的文件（模型 / 优化器 / 训练循环全在这里）。

仿 karpathy/autoresearch：本文件是实验对象本身。每次实验 = 对本文件的一次
修改 + 在固定墙钟预算（prepare.TIME_BUDGET_SECONDS，禁改）下运行一次。

约束（由 prepare.py 固定，不得绕过）：
  - 数据与划分来自 prepare.load_all() / prepare.split()
  - 指标 = 最终 val_loss（prepare.evaluate 的口径），唯一 keep/discard 依据
  - 预算耗尽即停，禁止超时训练

基线实现：TextCNN + Adam(1e-3)。输出最后一行 JSON：
  {"val_loss": 0.123, "val_acc": 0.95, "epochs": 12, "steps": 1176, "seconds": 60.1}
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
          "dropout": 0.5}  # Exp4: 加大模型
OPTIM = {"optimizer": "adamw", "lr": 1e-3, "momentum": 0.9, "beta1": 0.9,
         "weight_decay": 1e-2, "warmup_steps": 0, "clip": 0.0}  # Exp2: AdamW wd1e-2
WORD_DROPOUT = 0.15  # Exp8: 训练时随机删词（置 pad），数据增强+成员去相关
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
    if OPTIM["optimizer"] == "adamw":
        return torch.optim.AdamW(params, lr=OPTIM["lr"],
                                 betas=(OPTIM["beta1"], 0.999),
                                 weight_decay=OPTIM["weight_decay"])
    return torch.optim.Adam(params, lr=OPTIM["lr"],
                            betas=(OPTIM["beta1"], 0.999),
                            weight_decay=OPTIM["weight_decay"])

# ============================ 固定流程：预算内训练 + 评估 ====================

ENSEMBLE_K = 4  # Exp3: 4 成员集成，不同初始化


class Ensemble(nn.Module):
    """几何平均集成：forward 返回各成员 log_softmax 的均值（作为 logits）。"""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def member_logits(self, i, ids):
        return self.members[i](ids)

    def forward(self, ids):
        return torch.stack([m(ids).log_softmax(dim=-1)
                            for m in self.members]).mean(0)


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

    members, opts = [], []
    for i in range(ENSEMBLE_K):          # 每个成员独立初始化（多样性来源）
        torch.manual_seed(prepare.SEED * 1000 + i)
        m = Net(vocab_size).to(device)
        members.append(m)
        opts.append(make_optimizer([p for p in m.parameters() if p.requires_grad]))
    model = Ensemble(members)
    lossfn = nn.CrossEntropyLoss()

    t0 = time.time()
    epochs, steps = 0, 0
    val_loss = val_acc = float("nan")
    best = {"loss": float("inf"), "acc": 0.0, "epoch": 0, "state": None}
    n = len(Xtr)
    while time.time() - t0 < prepare.TIME_BUDGET_SECONDS:   # 墙钟预算
        epochs += 1
        for i, (m, opt) in enumerate(zip(members, opts)):
            g = torch.Generator(device=device)  # 各成员独立数据顺序（多样性）
            g.manual_seed(prepare.SEED * 7 + epochs * 101 + i)
            perm = torch.randperm(n, device=device, generator=g)
            for b0 in range(0, n, BATCH_SIZE):
                if time.time() - t0 >= prepare.TIME_BUDGET_SECONDS:
                    break
                steps += 1
                if OPTIM["warmup_steps"] > 0:
                    for grp in opt.param_groups:
                        grp["lr"] = OPTIM["lr"] * min(1.0, steps / OPTIM["warmup_steps"])
                sel = perm[b0:b0 + BATCH_SIZE]
                xb = Xtr[sel]
                if WORD_DROPOUT > 0:   # Exp8: 词 dropout（各成员独立掩码）
                    drop = (torch.rand(xb.shape, device=device) < WORD_DROPOUT)
                    xb = xb.masked_fill(drop & (xb != 0), 0)
                loss = lossfn(m(xb), ytr[sel])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if OPTIM["clip"] > 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in m.parameters() if p.requires_grad],
                        OPTIM["clip"])
                opt.step()
        val_loss, val_acc = prepare.evaluate(model, ids[va], labels[va], device)
        if val_loss < best["loss"]:   # 早停：保留集成 val_loss 最优的权重
            best = {"loss": val_loss, "acc": val_acc, "epoch": epochs,
                    "state": {k: v.detach().clone()
                              for k, v in model.state_dict().items()}}
        print(f"epoch {epochs}: ens val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
              f"(best {best['loss']:.4f} @ep{best['epoch']}) "
              f"({time.time() - t0:.1f}s)", flush=True)

    # 结束：恢复最优 checkpoint，用统一口径重新评估并报告
    if best["state"] is not None:
        model.load_state_dict(best["state"])
        val_loss, val_acc = prepare.evaluate(model, ids[va], labels[va], device)
        print(f"[early-stop] best epoch {best['epoch']}")

    print(json.dumps({
        "val_loss": round(val_loss, 6), "val_acc": round(val_acc, 4),
        "epochs": epochs, "steps": steps,
        "seconds": round(time.time() - t0, 1), "device": str(device)}))


if __name__ == "__main__":
    main()
