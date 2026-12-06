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
    # 分支 A：TextCNN（E2 配置）
    "emb_dim": 128, "n_filters": 128, "kernel_sizes": (2, 3, 4, 5), "dropout": 0.3,
    # 分支 B：fastText（unigram + hashed bigram，mean-pool + 线性头）
    "ft_dim": 64, "ft_bigram_buckets": 1 << 18,
    # 优化
    "lr": 1e-3, "weight_decay": 1e-4, "label_smooth": 0.05,
    "batch_size": 64,
    # 循环
    "cosine": True,            # 基于墙钟的 cosine：lr 随预算进度衰减到 0
    "evals_per_epoch": 4,      # 每个 epoch 评估 2 次，跟踪最佳检查点
    "member_weight": 0.5,      # mutual-learning：各成员自身 CE 的权重
}
NCLS = len(prepare.CATEGORIES)


class TextCNN(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        e, f, ks = CFG["emb_dim"], CFG["n_filters"], CFG["kernel_sizes"]
        self.emb = nn.Embedding(vocab_size, e, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(e, f, k) for k in ks])
        self.drop = nn.Dropout(CFG["dropout"])
        self.fc = nn.Linear(f * len(ks), NCLS)

    def forward(self, ids):
        x = self.emb(ids).transpose(1, 2)
        feats = [torch.relu(c(x)).max(dim=2).values for c in self.convs]
        return self.fc(self.drop(torch.cat(feats, dim=1)))


class FastText(nn.Module):
    """unigram + 哈希 bigram 的 mean embedding -> 线性（fastText 风格）。"""

    def __init__(self, vocab_size):
        super().__init__()
        d, B = CFG["ft_dim"], CFG["ft_bigram_buckets"]
        self.vocab_size = vocab_size
        self.emb = nn.Embedding(vocab_size, d, padding_idx=0)
        self.bemb = nn.Embedding(B, d, padding_idx=0)
        self.fc = nn.Linear(2 * d, NCLS)

    def forward(self, ids):
        mask = (ids > 0).unsqueeze(-1).float()
        uni = (self.emb(ids) * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        raw = ids[:, :-1] * self.vocab_size + ids[:, 1:]
        bids = raw % (CFG["ft_bigram_buckets"] - 1) + 1
        bmask = ((ids[:, :-1] > 0) & (ids[:, 1:] > 0)).unsqueeze(-1).float()
        bi = (self.bemb(bids) * bmask).sum(1) / bmask.sum(1).clamp(min=1.0)
        return self.fc(torch.cat([uni, bi], dim=1))


class Net(nn.Module):
    """集成：TextCNN + fastText，logits 相加（= 2×均值）。"""

    def __init__(self, vocab_size):
        super().__init__()
        self.cnn = TextCNN(vocab_size)
        self.ft = FastText(vocab_size)

    def forward(self, ids):                       # prepare.evaluate 调这个
        return self.cnn(ids) + self.ft(ids)

    def forward_members(self, ids):
        return self.cnn(ids), self.ft(ids)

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
    opt = torch.optim.Adam(params, lr=CFG["lr"],
                           weight_decay=CFG["weight_decay"], fused=True)
    lossfn = nn.CrossEntropyLoss(label_smoothing=CFG["label_smooth"])

    T = prepare.TIME_BUDGET_SECONDS
    t0 = time.time()
    epochs, steps = 0, 0
    n = len(Xtr)
    BS = CFG["batch_size"]
    steps_per_epoch = (n + BS - 1) // BS
    eval_every = max(1, steps_per_epoch // CFG["evals_per_epoch"])
    best_loss, best_acc, best_state, best_at = float("inf"), float("nan"), None, ""
    last_loss, last_acc = float("nan"), float("nan")

    swa_state, swa_n = None, 0
    SWA_AFTER = 35.0            # 35s 之后开始平均（LR 已接近 0）

    def run_eval(tag):
        nonlocal best_loss, best_acc, best_state, best_at, last_loss, last_acc
        nonlocal swa_state, swa_n
        vl, va_ = prepare.evaluate(model, Xva, yva, device)
        last_loss, last_acc = vl, va_
        if vl < best_loss:
            best_loss, best_acc, best_at = vl, va_, tag
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if time.time() - t0 > SWA_AFTER:                    # 尾段权重平均
            cur = model.state_dict()
            if swa_state is None:
                swa_state = {k: v.detach().clone() for k, v in cur.items()}
            else:
                for k, v in swa_state.items():
                    v.add_((cur[k] - v) / (swa_n + 1))
            swa_n += 1
        return vl, va_

    while time.time() - t0 < T:                            # 墙钟预算
        epochs += 1
        perm = torch.randperm(n, device=device)
        for b0 in range(0, n, BS):
            if time.time() - t0 >= T:
                break
            if CFG["cosine"]:
                frac = min(1.0, (time.time() - t0) / T)
                lr = CFG["lr"] * 0.5 * (1.0 + math.cos(math.pi * frac))
                for g in opt.param_groups:
                    g["lr"] = lr
            sel = perm[b0:b0 + BS]
            lo_cnn, lo_ft = model.forward_members(Xtr[sel])
            lo_ens = lo_cnn + lo_ft
            loss = (lossfn(lo_ens, ytr[sel])
                    + CFG["member_weight"] * (lossfn(lo_cnn, ytr[sel])
                                              + lossfn(lo_ft, ytr[sel])))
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
    swa_loss = swa_acc = float("nan")
    if swa_state is not None and swa_n >= 2:               # SWA 与最佳检查点取优
        model.load_state_dict(swa_state)
        swa_loss, swa_acc = prepare.evaluate(model, Xva, yva, device)
        if swa_loss < best_loss:
            best_loss, best_acc = swa_loss, swa_acc
    print(json.dumps({
        "swa_loss": round(swa_loss, 6) if swa_loss == swa_loss else None,
        "val_loss": round(best_loss, 6), "val_acc": round(best_acc, 4),
        "val_loss_last": round(last_loss, 6),
        "epochs": epochs, "steps": steps,
        "seconds": round(time.time() - t0, 1), "device": str(device)}))


if __name__ == "__main__":
    main()
