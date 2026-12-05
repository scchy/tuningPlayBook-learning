#!/usr/bin/env python3
"""plot_instability.py — 生成不稳定修复阶梯对比图（fix_ladder 执行记录）。"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))


def curve(name):
    ts, va = [], []
    with open(os.path.join(HERE, "results", f"{name}.curves.csv")) as f:
        for r in csv.DictReader(f):
            ts.append(int(r["step"]))
            va.append(float(r["val_acc"]))
    return ts, va


def main():
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for name, label, color, ls in [
        ("edge_nofix_1step", "lr=5, no fix (diverged @460)", "#d64545", "-"),
        ("fix_warmup_400", "lr=5, warmup=400 (diverged later)", "#e6a23c", "--"),
        ("fix_clip5", "lr=5, clip=5 (stable)", "#2c7be5", "-"),
    ]:
        ts, va = curve(name)
        ax.plot(ts, va, ls, color=color, label=label, linewidth=1.8)
    ax.set_xlabel("step (evaluated every step)")
    ax.set_ylabel("val accuracy")
    ax.set_title("instability: fix ladder step1 failed, step2 (clipping) fixed")
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(HERE, "plots", "instability_ladder.png")
    fig.savefig(out, dpi=150)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
