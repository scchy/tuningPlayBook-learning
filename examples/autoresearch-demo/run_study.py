#!/usr/bin/env python3
"""run_study.py — autoresearch 示例的批量执行与出图。

子命令：
  study  批量跑一组 trials.jsonl（由 tools/quasi_random_search.py 生成），
         汇总 results.csv，画超参数轴图（AN-1）与 best trials 训练曲线
  repeat 对单一配置用多个随机种子重复运行（AD-1 刻画 trial variance）

用法示例：
  python3 run_study.py study --trials trials/sgd.jsonl --prefix sgd
  python3 run_study.py repeat --config spaces/baseline.json --seeds 5 --prefix var
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import DEFAULTS, load_data, train  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
PLOTS = os.path.join(HERE, "plots")


def load_cfg(path):
    with open(path, encoding="utf-8") as f:
        return {**DEFAULTS, **json.load(f)}


# ---------------------------------------------------------------- study

def cmd_study(args):
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(PLOTS, exist_ok=True)
    with open(args.trials, encoding="utf-8") as f:
        trials = [json.loads(l) for l in f if l.strip()]

    rows, datas = [], {}
    for tr in trials:
        name = f"{args.prefix}_{tr['trial']:02d}"
        cfg = {**DEFAULTS, **tr["params"]}
        if cfg["seed"] is None:
            cfg["seed"] = args.seed
        if name not in datas:
            datas[name] = load_data(cfg["seed"])
        out, curves = train(cfg, datas[name], name)
        with open(os.path.join(RESULTS, f"{name}.curves.csv"), "w") as f:
            f.write("step,train_loss,val_loss,val_acc\n")
            for t, tl, vl, va in curves:
                f.write(f"{t},{tl:.6f},{vl:.6f},{va:.6f}\n")
        row = {"name": name, **tr["params"],
               "status": out["status"],
               "best_val_acc": out["best_val_acc"],
               "best_step": out["best_step"],
               "grad_p90": out["grad_norm_p90"],
               "seconds": out["seconds"]}
        rows.append(row)
        print(f"  {name}: {out['status']:10s} "
              f"best_val_acc={out['best_val_acc']} lr={tr['params'].get('lr')}")

    csv_path = os.path.join(RESULTS, f"{args.prefix}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"-> {csv_path} ({len(rows)} trials)")

    axis_plot(rows, args.prefix)
    curves_plot(rows, args.prefix, top_k=3)


def axis_plot(rows, prefix):
    """AN-1 超参数轴图：best_val_acc vs lr；不可行试验标红 X。"""
    ok = [r for r in rows if r["status"] == "ok" and r["best_val_acc"] is not None]
    bad = [r for r in rows if r["status"] != "ok"]
    fig, ax = plt.subplots(figsize=(6, 4))
    if ok:
        ax.scatter([r["lr"] for r in ok], [r["best_val_acc"] for r in ok],
                   s=45, color="#2c7be5", zorder=3, label="feasible")
    if bad:
        ax.scatter([r["lr"] for r in bad],
                   [max(r["best_val_acc"] or 0, 0.02) for r in bad],
                   s=70, color="#d64545", marker="x", zorder=3,
                   label="infeasible (diverged)")
    if ok:
        bst = max(ok, key=lambda r: r["best_val_acc"])
        ax.annotate(f"best lr={bst['lr']:.3g}\nacc={bst['best_val_acc']:.3f}",
                    (bst["lr"], bst["best_val_acc"]),
                    textcoords="offset points", xytext=(8, -14), fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("learning rate (log)")
    ax.set_ylabel("best val accuracy")
    ax.set_title(f"hyperparameter axis plot — {prefix}")
    ax.grid(alpha=.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    p = os.path.join(PLOTS, f"axis_{prefix}.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print(f"-> {p}")


def curves_plot(rows, prefix, top_k=3):
    """best top-K 试验的训练曲线（curve_diagnosis 输入）。"""
    ok = sorted((r for r in rows if r["status"] == "ok"),
                key=lambda r: -(r["best_val_acc"] or 0))[:top_k]
    fig, ax = plt.subplots(figsize=(6, 4))
    for r in ok:
        path = os.path.join(RESULTS, f"{r['name']}.curves.csv")
        ts, va, vl = [], [], []
        with open(path) as f:
            for row in csv.DictReader(f):
                ts.append(int(row["step"]))
                va.append(float(row["val_acc"]))
                vl.append(float(row["val_loss"]))
        ax.plot(ts, va, label=f"lr={r['lr']:.3g} val_acc")
        ax.plot(ts, vl, "--", alpha=.45)
    ax.set_xlabel("step")
    ax.set_ylabel("val acc (solid) / val loss (dashed)")
    ax.set_title(f"training curves of top-{top_k} — {prefix}")
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = os.path.join(PLOTS, f"curves_{prefix}.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print(f"-> {p}")


# ---------------------------------------------------------------- repeat

def cmd_repeat(args):
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(PLOTS, exist_ok=True)
    base = load_cfg(args.config)
    seeds = list(range(42, 42 + args.seeds))
    outs = []
    for s in seeds:
        cfg = {**base, "seed": s}
        out, _ = train(cfg, load_data(s), f"{args.prefix}_s{s}")
        outs.append(out)
        print(f"  seed={s}: best_val_acc={out['best_val_acc']} "
              f"({out['seconds']}s)")
    accs = [o["best_val_acc"] for o in outs]
    mean = sum(accs) / len(accs)
    var = sum((a - mean) ** 2 for a in accs) / (len(accs) - 1)
    summary = dict(prefix=args.prefix, seeds=seeds, accs=accs,
                   mean=round(mean, 4), std=round(var ** 0.5, 4),
                   min=round(min(accs), 4), max=round(max(accs), 4))
    with open(os.path.join(RESULTS, f"{args.prefix}_variance.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False))
    return summary


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    s1 = sub.add_parser("study")
    s1.add_argument("--trials", required=True)
    s1.add_argument("--prefix", required=True)
    s1.add_argument("--seed", type=int, default=42)
    s1.set_defaults(fn=cmd_study)

    s2 = sub.add_parser("repeat")
    s2.add_argument("--config", required=True)
    s2.add_argument("--seeds", type=int, default=5)
    s2.add_argument("--prefix", required=True)
    s2.set_defaults(fn=cmd_repeat)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
