#!/usr/bin/env python3
"""eval_te_lm.py — v2.2 LM 实验室统一评测 + 轨迹采集 harness（人类基建）。

用法（在臂目录下）：
    /home/scc/anaconda3/envs/LLM/bin/python -I <harness>/eval_te_lm.py train.py

评测路径（优先级）：
  1. prepare.final_eval()——train.py 按协议调用了 prepare.finalize(predict_fn)
     （v2.1 收尾契约：id 块→logits 接口），val/test 双评；
  2. 诊断兜底：包裹 prepare.evaluate 截获「最后一次 va 调用的模型」
     （v1 式 model(idx)->logits 路径），val/test 双评；正式 v2 run 不予接收。

轨迹：包裹 prepare.evaluate，仅 split="va" 的调用记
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


def _wrapped(model, device, split="va", batch=64):
    r = _real(model, device, split, batch)
    if split == "va":
        _calls.append(model)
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
        sys.exit("ERROR: train.py 既未调用 prepare.finalize()，也未在 va 划分"
                 "调用 prepare.evaluate——无法截获最终模型，无法评测 test")
    model = _calls[-1]
    dev = next(model.parameters()).device
    va, vab = _real(model, dev, "va")
    te, teb = _real(model, dev, "te")
    metrics = {"val_loss": va, "val_bpb": vab, "test_loss": te, "test_bpb": teb}

print("EVALPATH:" + eval_path)
print("TEJSON:" + json.dumps({
    "val_loss": round(metrics["val_loss"], 4),
    "val_bpb": round(metrics["val_bpb"], 3),
    "test_loss": round(metrics["test_loss"], 4),
    "test_bpb": round(metrics["test_bpb"], 3),
}))
