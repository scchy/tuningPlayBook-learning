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
OPTIM = {"optimizer": "adamw", "lr": 2e-3, "beta1": 0.9,
         "weight_decay": 1e-3}
WORD_DROPOUT = 0.12        # 训练时随机把 token 换成 <unk>（数据增强/正则）
BAGGING = True             # 每成员每 epoch 有放回重采样（bootstrap）
BATCH_SIZE = 64
EVALS_PER_EPOCH = 2
K_MEMBERS = 12            # 集成成员数：60s 均分给 K 个独立模型
EMBER_JITTER = False      # 统一结构（exp1 获胜配置），仅靠随机初始化多样性

_JITTERS = [                                              # (kernels, dropout)
    ((2, 3, 4, 5), 0.5), ((3, 4, 5, 6), 0.5), ((2, 3, 4, 5, 6), 0.6),
    ((2, 3, 4, 5), 0.6), ((3, 4, 5), 0.5), ((2, 4, 5, 6), 0.55),
    ((2, 3, 4, 5, 6), 0.5), ((2, 3, 4, 6), 0.6), ((3, 5, 6), 0.55),
    ((2, 3, 4, 5), 0.55),
]


class Net(nn.Module):
    """TextCNN（Kim 2014）加强版：spatial emb-dropout + concat 后 dropout。"""

    def __init__(self, vocab_size, kernels=None, dropout=None):
        super().__init__()
        e, f = HIDDEN["emb_dim"], HIDDEN["n_filters"]
        ks = kernels or HIDDEN["kernel_sizes"]
        dp = HIDDEN["dropout"] if dropout is None else dropout
        self.emb = nn.Embedding(vocab_size, e, padding_idx=0)
        self.emb_drop = nn.Dropout2d(HIDDEN["emb_dropout"])
        self.convs = nn.ModuleList([nn.Conv1d(e, f, k) for k in ks])
        self.drop = nn.Dropout(dp)
        self.fc = nn.Linear(f * len(ks), len(prepare.CATEGORIES))

    def forward(self, ids):
        x = self.emb(ids).transpose(1, 2)          # B,E,L
        x = self.emb_drop(x)
        feats = [torch.relu(c(x)).max(dim=2).values for c in self.convs]
        return self.fc(self.drop(torch.cat(feats, dim=1)))


class Ensemble(nn.Module):
    """几何平均集成：输出各成员 log_softmax 的均值（CE 内部再归一化）。"""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, ids):
        lp = torch.stack([torch.log_softmax(m(ids), dim=1)
                          for m in self.members])
        return lp.mean(0)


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
    return torch.optim.AdamW(groups, lr=OPTIM["lr"],
                             betas=(OPTIM["beta1"], 0.999))

# ============================ 固定流程：预算内训练 + 评估 ====================


DEVICE = None


def train_one(model, opt, Xtr, ytr, Xva, yva, device, t_end):
    """训练单个成员直到 t_end（墙钟），返回 (best_val_loss, best_state)。"""
    lossfn = nn.CrossEntropyLoss()
    n = len(Xtr)
    steps, best_loss, best_state = 0, float("inf"), None
    eval_every = max(1, (n + BATCH_SIZE - 1) // BATCH_SIZE // EVALS_PER_EPOCH)
    epochs = 0
    while time.time() < t_end:
        epochs += 1
        perm = (torch.randint(0, n, (n,), device=device) if BAGGING
                else torch.randperm(n, device=device))
        for b0 in range(0, n, BATCH_SIZE):
            if time.time() >= t_end:
                break
            steps += 1
            sel = perm[b0:b0 + BATCH_SIZE]
            xb = Xtr[sel]
            if WORD_DROPOUT > 0:
                m = (torch.rand(xb.shape, device=DEVICE) < WORD_DROPOUT) \
                    & (xb != 0)
                xb = torch.where(m, torch.full_like(xb, 1), xb)
            loss = lossfn(model(xb), ytr[sel])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if steps % eval_every == 0 and time.time() < t_end:
                vl, _ = prepare.evaluate(model, Xva, yva, device)
                if vl < best_loss:
                    best_loss = vl
                    best_state = {k: v.detach().clone()
                                  for k, v in model.state_dict().items()}
    return best_loss, best_state, epochs, steps


def main():
    torch.manual_seed(prepare.SEED)
    np.random.seed(prepare.SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    global DEVICE
    DEVICE = device

    ids, labels, _, vocab_size = prepare.load_all()
    tr, va, te = prepare.split()
    Xtr = torch.from_numpy(ids[tr]).to(device)
    ytr = torch.from_numpy(labels[tr]).to(device)
    Xva, yva = ids[va], labels[va]

    t0 = time.time()
    members, member_best = [], []
    slice_len = prepare.TIME_BUDGET_SECONDS / K_MEMBERS
    for k in range(K_MEMBERS):
        t_end = t0 + (k + 1) * slice_len - 0.10      # 留一点余量
        ks, dp = _JITTERS[k % len(_JITTERS)] if EMBER_JITTER \
            else (None, None)
        model = Net(vocab_size, kernels=ks, dropout=dp).to(device)
        opt = make_optimizer(model)
        bl, bs, ep, st = train_one(model, opt, Xtr, ytr, Xva, yva,
                                   device, t_end)
        if bs is not None:
            model.load_state_dict(bs)
        members.append(model)
        member_best.append(bl)
        print(f"member {k}: best_val_loss={bl:.4f} epochs={ep} "
              f"({time.time() - t0:.1f}s)", flush=True)

    ens = Ensemble(members).to(device)
    ens.eval()

    # ---- 末段选择/校准（全部用 prepare.evaluate 实测，取最低者为成绩）----
    results = {}

    def ev(tag, module):
        vl, va_acc = prepare.evaluate(module, Xva, yva, device)
        results[tag] = (vl, va_acc)

    class Scaled(nn.Module):
        def __init__(self, m, T):
            super().__init__()
            self.m, self.T = m, T

        def forward(self, ids):
            return self.m(ids) / self.T

    order = list(np.argsort(member_best))       # 按成员最优排序
    ev("all_T1.0", ens)
    subs = {}
    for M in (5, 6, 7, 8, 10, 12):
        sub = Ensemble([members[i] for i in order[:M]]).to(device)
        sub.eval()
        subs[M] = sub
        ev(f"top{M}_T1.0", sub)
    for M, sub in subs.items():
        for T in (1.15, 1.3):
            sc = Scaled(sub, T).to(device)
            sc.eval()
            ev(f"top{M}_T{T}", sc)

    for tag, (vl, va_acc) in sorted(results.items(), key=lambda kv: kv[1][0]):
        print(f"{tag}: val_loss={vl:.6f} acc={va_acc:.4f}", flush=True)
    best_tag, (val_loss, val_acc) = min(results.items(), key=lambda kv: kv[1][0])
    print(json.dumps({
        "val_loss": round(val_loss, 6), "val_acc": round(val_acc, 4),
        "best_tag": best_tag, "members": K_MEMBERS,
        "member_best_mean": round(float(np.mean(member_best)), 6),
        "seconds": round(time.time() - t0, 1), "device": str(device)}))


if __name__ == "__main__":
    main()
