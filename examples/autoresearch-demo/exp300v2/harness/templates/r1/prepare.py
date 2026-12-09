#!/usr/bin/env python3
"""prepare.py — 固定的数据准备与评估工具（autoresearch 实验室）。

仿 karpathy/autoresearch 的职责划分：本文件由人类维护，agent **禁止修改**。
提供：数据下载/分词/词表缓存、固定的 train/val/test 划分、统一的评估协议、
收尾钩子 finalize/final_eval（v2.1 新增，见文末）。

固定常量（agent 不得绕过）：
  - TIME_BUDGET_SECONDS: 每次实验的墙钟训练预算，改任何东西都在同一预算下比较
  - SEED: 数据划分种子（所有实验共用同一划分，保证可比）
  - METRIC: val_loss（越低越好）——唯一的 keep/discard 依据

CLI：
  python prepare.py    # 打印数据概况
"""
from __future__ import annotations

import json
import os
import re

import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------------ 固定常量
TIME_BUDGET_SECONDS = 300.0     # 每次实验的训练墙钟预算
EVAL_EVERY_EPOCH = True
SEED = 42
MAX_LEN = 256
VOCAB_SIZE, MIN_FREQ = 20000, 2
CATEGORIES = ["comp.graphics", "rec.sport.baseball", "sci.space",
              "talk.politics.mideast"]
METRIC, LOWER_IS_BETTER = "val_loss", True

CACHE = os.path.join(HERE, "data_cache.npz")
_TOKEN = re.compile(r"[a-z0-9']+")


# ------------------------------------------------------------------ 数据


def _build_cache():
    train = fetch_20newsgroups(subset="train", categories=CATEGORIES,
                               random_state=0)
    test = fetch_20newsgroups(subset="test", categories=CATEGORIES,
                              random_state=0)
    texts = train.data + test.data
    labels = np.concatenate([train.target, test.target])
    tokenized = [_TOKEN.findall(t.lower()) for t in texts]
    idx_all = np.arange(len(texts))
    tr_idx, _ = train_test_split(idx_all, train_size=0.8, random_state=SEED,
                                 stratify=labels)
    freq: dict = {}
    for i in tr_idx:
        for w in tokenized[i]:
            freq[w] = freq.get(w, 0) + 1
    vocab = {"<pad>": 0, "<unk>": 1}
    for w, c in sorted(freq.items(), key=lambda kv: -kv[1]):
        if c >= MIN_FREQ and len(vocab) < VOCAB_SIZE:
            vocab[w] = len(vocab)
    ids = np.zeros((len(texts), MAX_LEN), dtype=np.int64)
    for i, toks in enumerate(tokenized):
        row = [vocab.get(w, 1) for w in toks[:MAX_LEN]]
        ids[i, :len(row)] = row
    lengths = np.array([min(len(t), MAX_LEN) for t in tokenized],
                       dtype=np.int64)
    np.savez_compressed(CACHE, ids=ids, labels=labels.astype(np.int64),
                        lengths=lengths, vocab_size=len(vocab),
                        texts=np.array(texts))
    return ids, labels.astype(np.int64), lengths, len(vocab)


def load_all():
    """返回 (ids, labels, lengths, vocab_size)，划分索引由 split() 给出。"""
    if os.path.exists(CACHE):
        z = np.load(CACHE)
        if "texts" not in z.files:      # v2.0 旧缓存无 texts：重建
            os.remove(CACHE)
        else:
            return (z["ids"], z["labels"], z["lengths"], int(z["vocab_size"]))
    return _build_cache()


def texts():
    """全部原始文本（list[str]，与 load_all().ids 同序）。"""
    load_all()                          # 确保缓存为 v2.1 格式
    z = np.load(CACHE)
    return [str(t) for t in z["texts"]]


def split():
    """固定的 8/1/1 划分索引（所有实验共用，保证可比）。"""
    _, labels, _, _ = load_all()
    n = len(labels)
    rng = np.random.RandomState(SEED)
    idx = rng.permutation(n)  # train_test_split 等价实现，固定不变
    n_tr = int(n * 0.8)
    n_val = int(n * 0.1)
    return idx[:n_tr], idx[n_tr:n_tr + n_val], idx[n_tr + n_val:]


# ------------------------------------------------------------------ 评估协议


def evaluate(model, X, y, device, batch=512):
    """统一评估：model(ids_tensor)->logits。返回 (mean_ce_loss, acc)。
    任何实验的 metric 必须来自本函数或 finalize()（val 划分 + 固定 batch），
    禁止改口径。"""
    import torch
    model.eval()
    tot_loss, correct, n_seen = 0.0, 0, 0
    lossfn = torch.nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(X[i:i + batch]).to(device)
            yb = torch.from_numpy(y[i:i + batch]).to(device)
            logits = model(xb)
            tot_loss += float(lossfn(logits, yb))
            correct += int((logits.argmax(1) == yb).sum())
            n_seen += len(xb)
    model.train()
    return tot_loss / n_seen, correct / n_seen


# ------------------------------------------------------- 收尾钩子（v2.1 契约）

_FINAL_FN = None


def _probs_loss_acc(predict_fn, idx, labels):
    t = texts()
    scores = predict_fn([str(x) for x in np.asarray(t)[idx]])
    if hasattr(scores, "detach"):
        scores = scores.detach().cpu().numpy()
    probs = np.asarray(scores, dtype=np.float64)
    expected = (len(idx), len(CATEGORIES))
    if probs.shape != expected:
        raise ValueError(f"predict_fn 输出形状 {probs.shape}，应为 {expected}")
    if not np.isfinite(probs).all():
        raise ValueError("predict_fn 输出含 NaN/Inf")
    if (probs < 0).any():
        raise ValueError("predict_fn 必须输出非负概率/权重；logits 请先 softmax")
    row_sums = probs.sum(axis=1, keepdims=True)
    if not np.isfinite(row_sums).all() or (row_sums <= 0).any():
        raise ValueError("predict_fn 每行概率/权重之和必须为有限正数")
    probs = probs / row_sums
    y = labels[idx]
    loss = float(-np.log(np.clip(probs[np.arange(len(y)), y],
                                 1e-12, 1.0)).mean())
    acc = float((probs.argmax(axis=1) == y).mean())
    return loss, acc


def finalize(predict_fn):
    """收尾钩子——最终版 train.py 在结束前**必须调用一次**（协议契约）。

    接口：predict_fn(texts: list[str]) -> np.ndarray [N, 4] 类别概率
    （可为非负未归一化权重，行内归一化在此完成；logits 须先 softmax；
    torch/np 皆可，内部自行处理分批与设备）。
    任何模型家族（prepare 词表 TextCNN / HF tokenizer 预训练模型 / 集成）
    都必须包成这个纯文本→概率接口。

    行为：立即在 val 划分上评估，打印末行 JSON（val_loss / val_acc）。
    test 划分不经过本函数——统一复测由 harness 调 final_eval() 完成。
    """
    global _FINAL_FN
    _FINAL_FN = predict_fn
    _, labels, _, _ = load_all()
    _, va, _ = split()
    va_loss, va_acc = _probs_loss_acc(predict_fn, va, labels)
    print(json.dumps({"val_loss": round(va_loss, 6),
                      "val_acc": round(va_acc, 4), "finalized": True}),
          flush=True)
    return va_loss, va_acc


def final_eval():
    """harness 专用：用 finalize() 注册的 predict_fn 做 val/test 双评。

    返回 dict（val_loss/val_acc/test_loss/test_acc）；未注册则抛错。"""
    if _FINAL_FN is None:
        raise RuntimeError("train.py 未调用 prepare.finalize()")
    _, labels, _, _ = load_all()
    _, va, te = split()
    out = {}
    for name, idx in (("val", va), ("test", te)):
        loss, acc = _probs_loss_acc(_FINAL_FN, idx, labels)
        out[f"{name}_loss"] = loss
        out[f"{name}_acc"] = acc
    return out


# ------------------------------------------------------------------ EDA 导出（已移除，见 program.md）


if __name__ == "__main__":
    ids, labels, lengths, vs = load_all()
    tr, va, te = split()
    print(f"docs={len(ids)} vocab={vs} train/val/test="
          f"{len(tr)}/{len(va)}/{len(te)} budget={TIME_BUDGET_SECONDS}s "
          f"metric={METRIC} (lower is better)")
