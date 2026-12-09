#!/usr/bin/env python3
"""eval_curve.py — cls300 复测轨迹补采 harness（人类基建，不改臂代码）。

用法（在臂目录下）：
    /home/scc/anaconda3/envs/LLM/bin/python -I <cls300>/eval_curve.py train.py

原理：与 eval_te.py 同款包裹——exec 臂的最终 train.py，截获 prepare.evaluate
的每次调用，把 (墙钟秒, val_loss) 打成 CURVE: 行；训练结束后对最后一次评估
的模型做 val/test 双评估（TEJSON: 行）。

用途：cls300/A 的 train.py 只打成员摘要、不留逐 epoch 曲线，本脚本补采 5 次
同配置重训的轨迹。官方成绩口径不变，仍以 eval_te.py 的 logs/test_results.jsonl
为准；本脚本产物只用于轨迹可视化。
"""
import json
import os
import runpy
import sys
import time

sys.path.insert(0, os.getcwd())  # -I 模式下找到臂目录的 prepare.py
import numpy as np
import prepare

_real = prepare.evaluate
_t0 = time.time()
_calls = []


def _wrapped(model, X, y, device, batch=512):
    r = _real(model, X, y, device)
    _calls.append((model, device))
    print(f"CURVE: {time.time() - _t0:.1f} {r[0]:.6f}", flush=True)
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
