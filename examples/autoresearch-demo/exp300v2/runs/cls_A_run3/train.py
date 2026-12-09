#!/usr/bin/env python3
"""train.py — Round 7 (v7): 纯 CNN emb128 极速成员 × 大成员数 + dev 选温度 τ。

本轮单一目标（P3 为主，τ 为低风险附带项）：「同 R3 配方但 emb/nf 固定 128
（成员提速 ~2× → M≈45+），加 dev 上选择的输出温度 τ（< 1 收紧被平均压平的
置信度），能否显著压过 R6 名义最优 0.042929？」
变量清单（vs R6/R3；回滚点=snapshots/train_r3.py 与 train_r6.py）：
  1) 容量：emb_dim/n_filters 由 {128,256} 混合 → 全 128（R3/R6 证据：128/128
     配置 dev 0.065-0.078，与 256 同档——质量不变、速度 ~2×）
  2) 成员数上限 24→48（时间自适应；AD-4：预算=吞吐×步数）
  3) 输出温度 τ ∈ {0.85, 0.925, 1.0, 1.08}：dev 上按集成混合 CE 选（val 不参与）；
     predict_fn 输出 p^τ 后行归一化（非负，满足 finalize 契约）
放弃的方向（记录证据）：
  - top-N 配置浓缩：成员级 dev 差异 < 种子噪声（cfg2 两种子 dev 0.1013/0.0715）
    → 违 AD-1，不做（见台账 R6）
  - GRU 混编：见 R6（ED-6 违规代价，50ep 下欠拟合）
"""
from __future__ import annotations

import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn

import prepare

HERE = os.path.dirname(os.path.abspath(__file__))
TOK = re.compile(r"[a-z0-9']+")
N_CLASS = len(prepare.CATEGORIES)

# ---------------------------- R7 空间：128-only --------------------------
SPACE = {
    "lr":           {"type": "loguniform", "low": 8e-4, "high": 3e-3},
    "weight_decay": {"type": "loguniform", "low": 3e-5, "high": 1e-4},
    "dropout":      {"type": "uniform",     "low": 0.3,  "high": 0.6},
    "emb_dim":      {"type": "choice",      "values": [128]},
    "n_filters":    {"type": "choice",      "values": [128]},
}
BATCH = 64
EPOCHS = 50
KERNELS = (2, 3, 4, 5)
MAX_K = max(KERNELS)
MAX_MEMBERS = 48
MEMBER_SEED0 = 1000
DEV_SEED, DEV_FRAC = 2024, 0.1
MARGIN = 8.0
TAU_GRID = [0.85, 0.925, 1.0, 1.08]


def quasi_random_configs(n=16, seed=42):
    sys.path.insert(0, os.path.join(HERE, "tools"))
    import quasi_random_search as qrs
    return [t["params"] for t in qrs.generate(SPACE, n, seed=seed)]


class TextCNN(nn.Module):
    def __init__(self, vocab_size, emb_dim, n_filters, kernel_sizes, dropout,
                 n_class=N_CLASS):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.convs = nn.ModuleList(
            [nn.Conv1d(emb_dim, n_filters, k) for k in kernel_sizes])
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(n_filters * len(kernel_sizes), n_class)

    def forward(self, ids):
        x = self.emb(ids).transpose(1, 2)
        feats = [torch.relu(c(x)).max(dim=2).values for c in self.convs]
        return self.fc(self.drop(torch.cat(feats, dim=1)))


def train_member(cfg, seed, vocab_size, X, y, dev_np, device, deadline):
    """同 R3（常数 lr + dev 回溯最佳检查点，EN-3）。返回 (model, best_dev, best_ep)。"""
    torch.manual_seed(seed)
    model = TextCNN(vocab_size, int(cfg["emb_dim"]), int(cfg["n_filters"]),
                    KERNELS, float(cfg["dropout"])).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]),
                            weight_decay=float(cfg["weight_decay"]))
    lossfn = nn.CrossEntropyLoss()
    Xdev, ydev = dev_np[0], dev_np[1]
    n = len(X)
    best_dev, best_ep, best_state = float("inf"), -1, None
    for ep in range(EPOCHS):
        if time.time() >= deadline:
            break
        model.train()
        perm = torch.randperm(n, device=device)
        for b0 in range(0, n, BATCH):
            if time.time() >= deadline:
                break
            sel = perm[b0:b0 + BATCH]
            loss = lossfn(model(X[sel]), y[sel])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        else:
            dev_loss, _ = prepare.evaluate(model, Xdev, ydev, device)
            if dev_loss < best_dev:
                best_dev = dev_loss
                best_ep = ep + 1
                best_state = {k: v.detach().clone()
                              for k, v in model.state_dict().items()}
        if time.time() >= deadline:
            break
    if best_state is None:
        return None, float("inf"), -1
    model.load_state_dict(best_state)
    model.eval()
    return model, best_dev, best_ep


def rebuild_vocab_map(ids):
    vocab_map = {}
    texts = prepare.texts()
    for i, t in enumerate(texts):
        for w, tid in zip(TOK.findall(str(t).lower())[:prepare.MAX_LEN],
                          ids[i]):
            vocab_map[w] = int(tid)
    return vocab_map


def neural_probs_on(members, ids_np, device, batch=512):
    out = np.zeros((len(ids_np), N_CLASS), dtype=np.float64)
    i = 0
    while i < len(ids_np):
        chunk = np.asarray(ids_np[i:i + batch])
        xb = torch.from_numpy(chunk).to(device)
        acc = None
        with torch.no_grad():
            for m in members:
                m.eval()
                p = torch.softmax(m(xb), dim=1)
                acc = p if acc is None else acc + p
        out[i:i + batch] = (acc / len(members)).float().cpu().numpy()
        i += batch
    return out


def texts_to_ids(texts, vocab_map):
    seqs = []
    for t in texts:
        toks = TOK.findall(str(t).lower())[:prepare.MAX_LEN]
        seqs.append([vocab_map.get(w, 1) for w in toks])
    L = MAX_K
    for s in seqs:
        L = max(L, len(s))
    arr = np.zeros((len(seqs), L), dtype=np.int64)
    for j, s in enumerate(seqs):
        arr[j, :len(s)] = s
    return arr


def apply_tau(probs, tau):
    q = probs ** tau
    return q / q.sum(axis=1, keepdims=True)


def ce_on(probs, y):
    return float(-np.log(np.clip(
        probs[np.arange(len(y)), y], 1e-12, 1.0)).mean())


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ids, labels, _, vocab_size = prepare.load_all()
    tr, va, _ = prepare.split()

    rng = np.random.RandomState(DEV_SEED)
    ptr = rng.permutation(len(tr))
    n_dev = int(len(tr) * DEV_FRAC)
    dev_idx = tr[ptr[:n_dev]]
    fit_idx = tr[ptr[n_dev:]]
    X_fit = torch.from_numpy(ids[fit_idx]).to(device)
    y_fit = torch.from_numpy(labels[fit_idx]).to(device)
    dev_np = (ids[dev_idx], labels[dev_idx])
    va_np = (ids[va], labels[va])
    ydev = labels[dev_idx]

    vocab_map = rebuild_vocab_map(ids)
    configs = quasi_random_configs(n=16, seed=42)

    t0 = time.time()
    deadline = t0 + prepare.TIME_BUDGET_SECONDS - MARGIN
    members, dev_hist = [], []
    mi = 0
    while mi < MAX_MEMBERS:
        if time.time() >= deadline:
            break
        cfg = configs[mi % len(configs)]
        model, best_dev, best_ep = train_member(
            cfg, MEMBER_SEED0 + mi, vocab_size, X_fit, y_fit, dev_np, device,
            deadline)
        if model is None:
            print(f"member {mi}: 未能完成一个 dev 评估，跳过", flush=True)
            break
        members.append(model)
        dev_hist.append(best_dev)
        vl, vacc = prepare.evaluate(model, va_np[0], va_np[1], device)  # 报告用
        print(f"member {mi}: dev_best={best_dev:.4f} val={vl:.4f} "
              f"acc={vacc:.4f} best_ep={best_ep} cfg={json.dumps(cfg)}",
              flush=True)
        mi += 1

    if not members:
        raise RuntimeError("没有任何成员完成训练——本轮无效")

    # ---- 温度 τ：dev 集成混合 CE 上选（val 不参与） ----
    neural_dev_probs = neural_probs_on(members, ids[dev_idx], device)
    tau_ce = {}
    for tau in TAU_GRID:
        tau_ce[tau] = ce_on(apply_tau(neural_dev_probs.copy(), tau), ydev)
    tau_star = min(tau_ce, key=tau_ce.get)
    tau_str = json.dumps({str(t): round(c, 4) for t, c in tau_ce.items()})
    print(f"tau_ce(dev)={tau_str} tau*={tau_star}", flush=True)

    def predict_fn(texts):
        texts = list(texts)
        if not texts:
            return np.zeros((0, N_CLASS))
        probs = neural_probs_on(members, texts_to_ids(texts, vocab_map),
                                device)
        return apply_tau(probs, tau_star)

    print(json.dumps({
        "round": 7, "members": len(members),
        "dev_best_mean": round(float(np.mean(dev_hist)), 4),
        "dev_best_min": round(float(np.min(dev_hist)), 4),
        "tau_star": tau_star,
        "train_seconds": round(time.time() - t0, 1),
        "device": str(device)}), flush=True)
    prepare.finalize(predict_fn)


if __name__ == "__main__":
    main()