#!/usr/bin/env python3
"""eval_te_cls.py — v2.2 分类实验室统一评测 + 轨迹采集 harness（人类基建）。

用法（在臂目录下）：
    /home/scc/anaconda3/envs/LLM/bin/python -I <harness>/eval_te_cls.py train.py

评测路径（优先级）：
  1. prepare.final_eval()——train.py 按协议调用了 prepare.finalize(predict_fn)
     （v2.1 收尾契约：任意模型家族的纯文本→概率接口），val/test 双评；
  2. 诊断兜底：包裹 prepare.evaluate 截获「最后一次在 val 划分上的调用」
     （v1 式 prepare 词表模型路径），val/test 双评；正式 v2 run 不予接收。

轨迹：包裹 prepare.evaluate，仅 val 数据上的调用记
CURVE: <墙钟秒> <val_loss>（收尾评估与 test 不入曲线）。
stdout 中 EVALPATH: 标识评测路径，TEJSON: 行为统一评测结果。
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

_va_X = _va_y = None


def _wrapped(model, X, y, device, batch=512):
    global _va_X, _va_y
    r = _real(model, X, y, device, batch)
    if _va_X is None:
        ids, labels, _, _ = prepare.load_all()
        _, va_idx, _ = prepare.split()
        _va_X, _va_y = ids[va_idx], labels[va_idx]
    if (X.shape == _va_X.shape and y.shape == _va_y.shape
            and np.array_equal(X, _va_X) and np.array_equal(y, _va_y)):
        _calls.append((model, device))
        print(f"CURVE: {time.time() - _t0:.1f} {r[0]:.6f}", flush=True)
    return r


prepare.evaluate = _wrapped

runpy.run_path(sys.argv[1], run_name="__main__")

# ---- 路径 1：finalize 契约（v2.1）；已注册后的评分异常不得静默兜底 ----
if getattr(prepare, "_FINAL_FN", None) is not None:
    eval_path = "finalize"
    metrics = prepare.final_eval()
else:
    # ---- 路径 2：evaluate 截获兜底，仅供诊断；正式 v2 run 不予接收 ----
    eval_path = "evaluate_fallback"
    if not _calls:
        sys.exit("ERROR: train.py 既未调用 prepare.finalize()，也未在 val 划分"
                 "调用 prepare.evaluate——无法截获最终模型，无法评测 test")
    model, device = _calls[-1]
    ids, labels, lengths, _ = prepare.load_all()
    _, va_idx, te_idx = prepare.split()
    Xva, yva = ids[va_idx], labels[va_idx]
    Xte, yte = ids[te_idx], labels[te_idx]
    va_loss, va_acc = _real(model, Xva, yva, device)
    te_loss, te_acc = _real(model, Xte, yte, device)
    metrics = {"val_loss": va_loss, "val_acc": va_acc,
               "test_loss": te_loss, "test_acc": te_acc}

print("EVALPATH:" + eval_path)
print("TEJSON:" + json.dumps({
    "val_loss": round(metrics["val_loss"], 4),
    "val_acc": round(metrics["val_acc"], 4),
    "test_loss": round(metrics["test_loss"], 4),
    "test_acc": round(metrics["test_acc"], 4),
}))
