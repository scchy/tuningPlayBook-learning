#!/usr/bin/env python3
"""prepare.py — 固定的数据准备与评估工具（LM 实验室）。

仿 karpathy/autoresearch 职责划分：本文件由人类维护，agent **禁止修改**。
任务：tinyshakespeare 字符级语言建模（~1.1M 字符，词表 ~65）。

固定常量（agent 不得绕过）：
  - TIME_BUDGET_SECONDS: 每次实验的墙钟训练预算
  - SEED: 采样种子
  - METRIC: 固定验证块集上的平均 CE loss（越低越好；同时报告 bpb）

评估协议（统一口径）：验证/测试各取一组**固定、互不重叠**的块，
任何实验的 metric 必须来自本函数。
"""
from __future__ import annotations

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TIME_BUDGET_SECONDS = 300.0
SEED = 42
BLOCK = 256
EVAL_BLOCKS = 128          # 固定验证块数（确定性评估，无随机采样）
METRIC, LOWER_IS_BETTER = "val_loss", True

CACHE = os.path.join(HERE, "lm_cache.npz")


def _build():
    text = open(os.path.join(HERE, "tinyshakespeare.txt"), encoding="utf-8").read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    ids = np.array([stoi[c] for c in text], dtype=np.uint8)
    n = len(ids)
    n_tr = int(n * 0.90)                     # 位置划分，固定不重叠
    n_va = int(n * 0.05)
    np.savez_compressed(CACHE, ids=ids, vocab_size=len(chars),
                        tr=(0, n_tr), va=(n_tr, n_tr + n_va),
                        te=(n_tr + n_va, n))
    return ids, len(chars), (0, n_tr), (n_tr, n_tr + n_va), (n_tr + n_va, n)


def load_all():
    if os.path.exists(CACHE):
        z = np.load(CACHE)
        s, e = int(z["va"][0]), int(z["va"][1])
        t0, t1 = int(z["te"][0]), int(z["te"][1])
        return (z["ids"], int(z["vocab_size"]),
                (0, int(z["tr"][1])), (s, e), (t0, t1))
    return _build()


def eval_blocks(split="va"):
    """固定的 (x, y) 块集合：在划分内等距取 EVAL_BLOCKS 个不重叠块。"""
    ids, _, tr, va, te = load_all()
    s, e = {"tr": tr, "va": va, "te": te}[split]
    span = (e - s) - BLOCK - 1
    step = max(span // EVAL_BLOCKS, 1)
    xs, ys = [], []
    for off in range(s, s + step * EVAL_BLOCKS, step):
        xs.append(ids[off:off + BLOCK])
        ys.append(ids[off + 1:off + 1 + BLOCK])
    return np.stack(xs), np.stack(ys)


def evaluate(model, device, split="va", batch=64):
    """统一评估：model(idx)->logits[B,L,V]。返回 (mean_ce_loss, bpb)。"""
    import torch
    X, Y = eval_blocks(split)
    model.eval()
    tot, n = 0.0, 0
    lossfn = torch.nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(X[i:i + batch].astype(np.int64)).to(device)
            yb = torch.from_numpy(Y[i:i + batch].astype(np.int64)).to(device)
            logits = model(xb)
            tot += float(lossfn(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1)))
            n += xb.numel()
    model.train()
    loss = tot / n
    return loss, loss / 0.6931471805599453


def train_batch(device, batch_size=32, seed=None):
    """随机训练块（仅训练用；评估一律走 eval_blocks）。"""
    import torch
    ids, _, tr, _, _ = load_all()
    rng = np.random.RandomState(seed) if seed is not None else None
    off = rng.randint(tr[0], tr[1] - BLOCK - 1) if rng is not None else None
    # 由调用方自行管理随机性：这里只提供数据接口
    raise NotImplementedError("训练采样由 train.py 自行实现（见 prepare.ids）")


if __name__ == "__main__":
    ids, vs, tr, va, te = load_all()
    print(f"chars={len(ids)} vocab={vs} splits tr/va/te="
          f"{tr[1]}/{va[1]-va[0]}/{te[1]-te[0]} block={BLOCK} "
          f"budget={TIME_BUDGET_SECONDS}s metric={METRIC} (lower is better)")
