#!/usr/bin/env python3
"""eval_te.py — 分类实验室统一口径 test 复测 harness（人类基建）。

用法（在臂目录下）：
    /home/scc/anaconda3/envs/LLM/bin/python -I <cls300>/eval_te.py train.py

原理：exec 臂的最终 train.py，包裹 prepare.evaluate 截获每次评估的模型；
训练结束后用**最后一次评估的模型**在 val / test 双评估（test 划分全程
未被任何 agent 触碰）。stdout 中 TEJSON: 行为复测结果。
"""
import json
import os
import runpy
import sys

sys.path.insert(0, os.getcwd())  # -I 模式下找到臂目录的 prepare.py
import numpy as np
import prepare

_real = prepare.evaluate
_calls = []


def _wrapped(model, X, y, device, batch=512):
    r = _real(model, X, y, device, batch)
    _calls.append((model, device))
    return r


prepare.evaluate = _wrapped

runpy.run_path(sys.argv[1], run_name="__main__")

if not _calls:
    sys.exit("ERROR: train.py 从未调用 prepare.evaluate，无法截获模型")
model, device = _calls[-1]

ids, labels, lengths, _ = prepare.load_all()
_, va_idx, te_idx = prepare.split()
Xva, yva = ids[va_idx], labels[va_idx]
Xte, yte = ids[te_idx], labels[te_idx]
va_loss, va_acc = prepare.evaluate(model, Xva, yva, device)
te_loss, te_acc = prepare.evaluate(model, Xte, yte, device)
print("TEJSON:" + json.dumps({
    "val_loss": round(va_loss, 4), "val_acc": round(va_acc, 4),
    "test_loss": round(te_loss, 4), "test_acc": round(te_acc, 4),
}))
