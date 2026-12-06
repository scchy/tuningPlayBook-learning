#!/usr/bin/env python3
"""aggregate.py — 从 logs/test_*_run*.log 聚合统一复测结果（lm300/cls300 通用）。
用法：python3 aggregate.py <lab_root>
输出：每臂 val/test 均值±标准差、膨胀率，及与自报口径的对照。"""
import json
import pathlib
import statistics as st
import sys

root = pathlib.Path(sys.argv[1])
rows = []
for log in sorted((root / "logs").glob("test_*_run*.log")):
    arm = log.stem.split("_")[1]
    txt = log.read_text(encoding="utf-8", errors="ignore")
    for line in txt.splitlines():
        if line.startswith("TEJSON:"):
            d = json.loads(line[7:])
            rows.append({"arm": arm, **d})

by = {}
for r in rows:
    by.setdefault(r["arm"], []).append(r)

print(f"{'臂':<4} {'n':>2} {'val 均值±σ':>18} {'test 均值±σ':>18} {'膨胀':>8}")
for arm in sorted(by):
    rs = by[arm]
    vs = [r["val_loss"] for r in rs]
    ts = [r["test_loss"] for r in rs]
    vm, vsd = st.mean(vs), (st.stdev(vs) if len(vs) > 1 else 0)
    tm, tsd = st.mean(ts), (st.stdev(ts) if len(ts) > 1 else 0)
    infl = (tm - vm) / vm * 100
    print(f"{arm:<4} {len(rs):>2} {vm:>10.4f} ±{vsd:.4f} {tm:>10.4f} ±{tsd:.4f} {infl:>+7.1f}%")
    for r in rs:
        print(f"     run: val {r['val_loss']} test {r['test_loss']}")
