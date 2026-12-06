#!/usr/bin/env python3
"""eval_te.py — 统一口径 test 复测 harness（人类基建，不属于 agent 可改范围）。

用法（在臂目录下）：
    /home/scc/anaconda3/envs/LLM/bin/python -I <lm300>/eval_te.py train.py

原理：以 __main__ 方式 exec 臂的最终 train.py，包裹 prepare.evaluate 截获
每次评估的模型引用；训练结束后用**最后一次评估的模型**（即该臂自报口径的
终版权重）在 va / te 双评估——test 集（te 划分）全程未被任何 agent 触碰。
stdout 中 TEJSON: 行为复测结果；train.py 自身的逐步日志保留在 stdout 里
（用于读取墙钟内 val 曲线是否过拟合回升）。
"""
import json
import os
import runpy
import sys

sys.path.insert(0, os.getcwd())  # -I 模式下找到臂目录的 prepare.py
import prepare

_real = prepare.evaluate
_calls = []


def _wrapped(model, device, split="va", batch=64):
    r = _real(model, device, split, batch)
    _calls.append(model)
    return r


prepare.evaluate = _wrapped

runpy.run_path(sys.argv[1], run_name="__main__")

if not _calls:
    sys.exit("ERROR: train.py 从未调用 prepare.evaluate，无法截获模型")
model = _calls[-1]
dev = next(model.parameters()).device
va, vab = prepare.evaluate(model, dev, "va")
te, teb = prepare.evaluate(model, dev, "te")
print("TEJSON:" + json.dumps({
    "val_loss": round(va, 4), "val_bpb": round(vab, 3),
    "test_loss": round(te, 4), "test_bpb": round(teb, 3),
}))
