#!/usr/bin/env python3
"""train.py — autoresearch 示例的可训练 pipeline（单次运行）。

任务：sklearn digits（8x8 手写数字，1797 样本，10 类）上的 MLP 分类。
实现：纯 numpy 手写前向/反向 + SGD(momentum)/Adam + warmup + 梯度裁剪，
配合《Tuning Playbook》协议的关键工程点：

  - EN-3 回溯最佳检查点：训练中跟踪验证集表现最好的权重，最终以它为准
  - AN-2 不可行试验：损失 NaN/Inf → status=infeasible
  - IN-2  记录未裁剪梯度全局范数（p90/max），供选择 clip 阈值
  - AD-3  测试集只在 --eval-test 时评估（发布阶段才碰测试集）

用法：
    python3 train.py --config cfg.json --name r1_sgd_01 --outdir results
输出：
    results/<name>.json         汇总指标
    results/<name>.curves.csv   逐步评估曲线（step,train_loss,val_loss,val_acc）
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

DEFAULTS = dict(
    optimizer="adam", lr=1e-3, momentum=0.9, beta1=0.9, beta2=0.999,
    epsilon=1e-8, weight_decay=0.0, warmup_steps=0, clip=0.0,
    batch_size=64, epochs=60, hidden_dim=64, seed=42, eval_every=0,
)


# ---------------------------------------------------------------- 数据


def load_data(seed: int):
    """标准化 + 8/1/1 划分（train/val/test），数据划分种子与训练种子共用。"""
    d = load_digits()
    X, y = d.data.astype(np.float64), d.target
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y)
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.5, random_state=seed, stratify=y_tmp)
    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-8
    return ((X_tr - mu) / sd, y_tr, (X_val - mu) / sd, y_val,
            (X_te - mu) / sd, y_te)


# ---------------------------------------------------------------- 模型


class MLP:
    """单隐层 MLP：64 -> hidden_dim -> 10，ReLU + softmax 交叉熵。"""

    def __init__(self, din, dout, hidden, rs):
        self.W1 = rs.randn(din, hidden) * np.sqrt(2.0 / din)
        self.b1 = np.zeros(hidden)
        self.W2 = rs.randn(hidden, dout) * np.sqrt(2.0 / hidden)
        self.b2 = np.zeros(dout)

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2]

    def forward(self, X):
        z1 = X @ self.W1 + self.b1
        a = np.maximum(z1, 0)
        logits = a @ self.W2 + self.b2
        return z1, a, logits

    def loss_and_grads(self, X, Y, weight_decay):
        B = len(X)
        z1, a, logits = self.forward(X)
        logits = logits - logits.max(1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(1, keepdims=True)
        loss = -np.log(p[np.arange(B), Y] + 1e-12).mean()
        loss += 0.5 * weight_decay * sum(
            float((W * W).sum()) for W in (self.W1, self.W2))
        dlogits = p
        dlogits[np.arange(B), Y] -= 1.0
        dlogits /= B
        gW2 = a.T @ dlogits + weight_decay * self.W2
        gb2 = dlogits.sum(0)
        da = dlogits @ self.W2.T
        dz1 = da * (z1 > 0)
        gW1 = X.T @ dz1 + weight_decay * self.W1
        gb1 = dz1.sum(0)
        return loss, [gW1, gb1, gW2, gb2]

    def evaluate(self, X, Y):
        _, _, logits = self.forward(X)
        loss = -np.log(
            np.exp(
                (logits - logits.max(1, keepdims=True))[np.arange(len(Y)), Y]
            ) + 1e-12).mean()
        return float(loss), float((logits.argmax(1) == Y).mean())


# ---------------------------------------------------------------- 训练


def global_norm(grads):
    return float(np.sqrt(sum(float((g * g).sum()) for g in grads)))


def train(cfg: dict, data, name: str, eval_test: bool = False):
    rs = np.random.RandomState(cfg["seed"])
    X_tr, y_tr, X_val, y_val, X_te, y_te = data
    model = MLP(X_tr.shape[1], 10, cfg["hidden_dim"], rs)
    params = model.params()

    opt = cfg["optimizer"]
    if opt == "sgd":
        state = [np.zeros_like(p) for p in params]          # momentum buffers
    elif opt == "adam":
        state = ([np.zeros_like(p) for p in params],
                 [np.zeros_like(p) for p in params])        # m, v
    else:
        raise ValueError(f"unknown optimizer {opt!r}")

    n = len(X_tr)
    steps_per_epoch = (n + cfg["batch_size"] - 1) // cfg["batch_size"]
    total_steps = steps_per_epoch * cfg["epochs"]
    eval_every = cfg["eval_every"] or steps_per_epoch       # 0 => 每轮一次

    best = {"val_acc": -1.0, "step": 0, "weights": None}
    curves, grad_norms = [], []
    status, t0 = "ok", time.time()
    t = 0
    stop = False
    for epoch in range(cfg["epochs"]):
        idx = rs.permutation(n)
        for b0 in range(0, n, cfg["batch_size"]):
            t += 1
            if cfg["warmup_steps"] > 0:
                lr_t = cfg["lr"] * min(1.0, t / cfg["warmup_steps"])
            else:
                lr_t = cfg["lr"]
            xb, yb = X_tr[idx[b0:b0 + cfg["batch_size"]]], y_tr[idx[b0:b0 + cfg["batch_size"]]]
            loss, grads = model.loss_and_grads(xb, yb, cfg["weight_decay"])
            if not np.isfinite(loss):
                status, stop = "infeasible", True
                break
            gn = global_norm(grads)
            grad_norms.append(gn)
            if cfg["clip"] > 0 and gn > cfg["clip"]:
                scale = cfg["clip"] / gn
                grads = [g * scale for g in grads]
            if opt == "sgd":
                for p, g, v in zip(params, grads, state):
                    v *= cfg["momentum"]
                    v += g
                    p -= lr_t * v
            else:
                m_list, v_list = state
                for i, (p, g) in enumerate(zip(params, grads)):
                    m_list[i] = cfg["beta1"] * m_list[i] + (1 - cfg["beta1"]) * g
                    v_list[i] = cfg["beta2"] * v_list[i] + (1 - cfg["beta2"]) * g * g
                    mhat = m_list[i] / (1 - cfg["beta1"] ** t)
                    vhat = v_list[i] / (1 - cfg["beta2"] ** t)
                    p -= lr_t * mhat / (np.sqrt(vhat) + cfg["epsilon"])

            if t % eval_every == 0:
                tl, _ = model.evaluate(xb, yb)
                vl, va = model.evaluate(X_val, y_val)
                curves.append((t, tl, vl, va))
                if va > best["val_acc"]:                     # EN-3 回溯最佳检查点
                    best.update(val_acc=va, step=t,
                                weights=copy.deepcopy(params))
        if stop:
            break

    # 汇总（infeasible 时保留已有曲线供诊断）
    q = float(np.percentile(grad_norms, 90)) if grad_norms else 0.0
    out = dict(
        name=name, config=cfg, status=status, steps_done=t,
        best_val_acc=round(best["val_acc"], 4) if best["weights"] else None,
        best_step=best["step"], final_train_loss=round(float(loss), 4),
        grad_norm_p90=round(q, 4),
        grad_norm_max=round(max(grad_norms), 4) if grad_norms else None,
        seconds=round(time.time() - t0, 2),
    )
    if eval_test and best["weights"]:
        for p, w in zip(params, best["weights"]):
            p[...] = w
        _, te_acc = model.evaluate(X_te, y_te)
        out["test_acc"] = round(te_acc, 4)
    return out, curves


# ---------------------------------------------------------------- CLI


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="JSON 配置文件")
    ap.add_argument("--name", required=True)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--eval-test", action="store_true",
                    help="仅在发布决策阶段使用（AD-3）")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        user_cfg = json.load(f)
    cfg = {**DEFAULTS, **user_cfg}

    data = load_data(cfg["seed"])
    out, curves = train(cfg, data, args.name, eval_test=args.eval_test)

    os.makedirs(args.outdir, exist_ok=True)
    with open(os.path.join(args.outdir, f"{args.name}.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.outdir, f"{args.name}.curves.csv"), "w",
              encoding="utf-8") as f:
        f.write("step,train_loss,val_loss,val_acc\n")
        for t, tl, vl, va in curves:
            f.write(f"{t},{tl:.6f},{vl:.6f},{va:.6f}\n")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
