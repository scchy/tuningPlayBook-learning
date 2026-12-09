# -*- coding: utf-8 -*-
"""v2_figures.py — exp300v2（隔离重跑，n=3/臂）文章配图 · 引流版。

数据源：
  终局指标 = logs/test_results.jsonl（18 行，内嵌于下方 FINAL，口径=统一重训评测）
  训练轨迹 = runs/<task>_<arm>_run<N>/eval.log（逐 50/100 步 val；成员时间清零，需累计）

输出（writing/assets/）：
  v2-cls-val-test-slope.png   分类任务 val→test 斜率图（升级版）
  v2-cls-runs-band.png        分类任务 9 发 best-so-far val 带状图（新）
  v2-lm-test-spread.png       LM 任务 test 分布图（升级版）
  v2-lm-runs-band.png         LM 任务 9 发 best-so-far val 带状图（新）

调色板（dataviz 技能默认三槽，已过 validate_palette.js，light 模式）：
  A=蓝 #2a78d6  B=橙 #eb6834  C=青绿 #1baf7a（青绿对 surface 对比度<3 → 全图直接标注补偿）
规范：2px 级线条、隐退网格、单一纵轴、结论式标题、直接标注。
"""
import re
import statistics as st

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os

_HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(_HERE, "exp300v2", "runs")
JSONL = os.path.join(_HERE, "exp300v2", "logs", "test_results.jsonl")
ASSETS = os.path.normpath(os.path.join(_HERE, "..", "..", "writing", "assets"))

# ---- 终局数据：直接读 logs/test_results.jsonl（权威源，禁止手抄）----
import json

FINAL = {}
for _r in map(json.loads, open(JSONL, encoding="utf-8")):
    FINAL.setdefault((_r["task"], _r["arm"]), {"val": {}, "test": {}})
    FINAL[(_r["task"], _r["arm"])]["val"][_r["run"]] = _r["val_loss"]
    FINAL[(_r["task"], _r["arm"])]["test"][_r["run"]] = _r["test_loss"]
assert len(FINAL) == 6 and all(len(v["val"]) == 3 for v in FINAL.values()), "jsonl 不完整"
for _k in FINAL:
    FINAL[_k] = {m: [d[i + 1] for i in range(3)] for m, d in FINAL[_k].items()}
INFLATION_B = ["+89%", "+159%", "+74%"]
ARM_NAME = {"A": "A 协议+性能技能", "B": "B 无技能", "C": "C 仅性能技能"}
ARM_SHORT = {"A": "A 协议", "B": "B 无技能", "C": "C 性能"}
COLOR = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a"}

INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
plt.rcParams.update({
    "font.family": "Noto Sans CJK JP",
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "text.color": INK,
    "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.unicode_minus": False,
})


def _spread(pairs, min_gap):
    """把一组 (key, y) 标签在垂直方向推开至少 min_gap，返回 key->新 y。"""
    ys = dict(pairs)
    for _ in range(60):
        moved = False
        items = sorted(ys.items(), key=lambda kv: kv[1])
        for (k1, y1), (k2, y2) in zip(items, items[1:]):
            if y2 - y1 < min_gap:
                mid = (y1 + y2) / 2
                ys[k1] = mid - min_gap / 2
                ys[k2] = mid + min_gap / 2
                moved = True
        if not moved:
            break
    return ys


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


# ---------------------------------------------------------------- 图 1：cls 斜率（升级）
def fig_cls_slope(path):
    fig, ax = plt.subplots(figsize=(10.0, 5.6), dpi=200)
    x_val, x_test = 0.10, 0.90
    means = {a: (st.mean(FINAL[("cls", a)]["val"]), st.mean(FINAL[("cls", a)]["test"]))
             for a in "ABC"}
    # test 水平参考带（"test 纹丝不动"锚点）
    lo = min(FINAL[("cls", a)]["test"] for a in "ABC")
    hi = max(FINAL[("cls", a)]["test"] for a in "ABC")
    ax.axhspan(min(lo), max(hi) + 0.002, color="#f0efec", zorder=0)
    ax.text(0.5, max(hi) + 0.002, "test 水平带：0.035–0.063（A 与 B 均值仅差 0.0002，t≈0.03）",
            ha="center", va="bottom", fontsize=9.5, color=MUTED)

    right_y = _spread([(a, means[a][1]) for a in "ABC"], 0.010)
    left_y = _spread([(a, means[a][0]) for a in "ABC"], 0.008)
    for arm in "ABC":
        c = COLOR[arm]
        runs = list(zip(FINAL[("cls", arm)]["val"], FINAL[("cls", arm)]["test"]))
        for v, t in runs:
            ax.plot([x_val, x_test], [v, t], color=c, lw=1.5, alpha=0.38, zorder=2,
                    solid_capstyle="round")
        ax.plot([x_val, x_test], [means[arm][0], means[arm][1]], color=c, lw=3.2,
                zorder=3, solid_capstyle="round")
        ax.scatter([x_val] * 3, [v for v, _ in runs], s=42, color=c, alpha=0.55,
                   edgecolor=SURFACE, linewidth=1.2, zorder=4)
        ax.scatter([x_test] * 3, [t for _, t in runs], s=42, color=c, alpha=0.55,
                   edgecolor=SURFACE, linewidth=1.2, zorder=4)
        ax.scatter([x_val, x_test], means[arm], s=150, color=c, edgecolor=SURFACE,
                   linewidth=2.0, zorder=5)
        ax.annotate(f"{ARM_SHORT[arm]}\n均值 {means[arm][1]:.4f}",
                    xy=(x_test, means[arm][1]), xytext=(x_test + 0.035, right_y[arm]),
                    fontsize=11.5, fontweight="bold", color=INK, va="center",
                    arrowprops=dict(arrowstyle="-", color=c, lw=1.2))
        ax.annotate(f"{ARM_SHORT[arm]}\n均值 {means[arm][0]:.4f}",
                    xy=(x_val, means[arm][0]), xytext=(0.015, left_y[arm]),
                    fontsize=11.5, fontweight="bold", color=INK, va="center",
                    ha="left", arrowprops=dict(arrowstyle="-", color=c, lw=1.2))
    # B 三轮膨胀标注
    for i, (v, t) in enumerate(zip(FINAL[("cls", "B")]["val"], FINAL[("cls", "B")]["test"])):
        ax.annotate(INFLATION_B[i], xy=(0.5, (v + t) / 2), fontsize=10.5, color=COLOR["B"],
                    fontweight="bold", ha="center",
                    bbox=dict(boxstyle="round,pad=0.22", fc=SURFACE, ec=COLOR["B"], lw=1.0))
    # 2.2 倍幻觉括注（val 侧）
    ax.annotate("", xy=(0.045, means["B"][0]), xytext=(0.045, means["A"][0]),
                arrowprops=dict(arrowstyle="<->", color=INK2, lw=1.4))
    ax.text(0.058, (means["A"][0] + means["B"][0]) / 2, "val 高估 2.2 倍\n→ 选型必错",
            fontsize=10.5, color=INK2, va="center", fontweight="bold")

    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 0.078)
    ax.set_xticks([x_val, x_test])
    ax.set_xticklabels(["验证集 val（log loss）", "测试集 test（log loss）"], fontsize=12)
    ax.set_ylabel("log loss（越低越好）", fontsize=11)
    _style(ax)
    ax.set_title("test 平手，val 分出诚谎：无技能臂把考卷当训练集，验证成绩虚低 2.2 倍",
                 fontsize=14.5, fontweight="bold", loc="left", pad=14, color=INK)
    ax.text(0, 1.015, "分类任务 · 3 臂 × 3 次独立运行 · 细线=单次运行，圆点=臂均值 · 统一重训评测",
            transform=ax.transAxes, fontsize=10, color=MUTED)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------- 台账轮次解析
RE_ROW = re.compile(r"^R?\s*(\d+)")


def parse_journal_rounds(task, arm, run):
    """EXPERIMENTS.md -> {轮次: 当轮 val_loss}。兼容三种台账形态：
    R 表格、数字表格、## R1 标题节（val_loss=…）。"""
    path = os.path.join(RUNS, f"{task}_{arm}_run{run}", "EXPERIMENTS.md")
    lines = open(path, encoding="utf-8").read().splitlines()
    rounds, val_col, start = {}, None, None
    for i, l in enumerate(lines):
        if l.startswith("|") and re.match(r"^\|\s*轮", l):
            cells = [c.strip().lower() for c in l.strip("|").split("|")]
            val_col = next((j for j, c in enumerate(cells) if "val" in c), None)
            if val_col is None:
                val_col = next((j for j, c in enumerate(cells) if "指标" in c), None)
            start = i + 1
            break
    if val_col is not None:
        for l in lines[start:]:
            if not l.startswith("|"):
                continue
            cells = [c.strip().replace("*", "") for c in l.strip("|").split("|")]
            m = RE_ROW.match(cells[0]) if cells else None
            if m and len(cells) > val_col:
                fm = re.search(r"\d+\.?\d*", cells[val_col])
                if fm:
                    r = int(m.group(1))
                    rounds.setdefault(r, float(fm.group()))
    if rounds:
        return rounds
    cur = None
    for l in lines:
        h = re.match(r"^#+\s*R?(\d+)\b", l)
        if h:
            cur = int(h.group(1))
            continue
        if cur is not None:
            vm = re.search(r"val_loss[=：:]\s*\**([\d.]+)", l)
            if vm and cur not in rounds:
                rounds[cur] = float(vm.group(1))
    return rounds


def round_best_curves(task, arm, n_rounds=9):
    """同臂 3 次运行的 best-so-far 轮次曲线，返回 (3, n_rounds)。轮次缺口/不足以前值延伸。"""
    rows = []
    for run in (1, 2, 3):
        d = parse_journal_rounds(task, arm, run)
        assert d, f"{task}_{arm}_run{run} 台账解析为空"
        out, cur = [], float("inf")
        for r in range(1, n_rounds + 1):
            if r in d:
                cur = min(cur, d[r])
            out.append(cur)
        rows.append(out)
    return np.array(rows)


# ---------------------------------------------------------------- 图 3：cls 轮次带状（新）
def fig_cls_band(path):
    fig, ax = plt.subplots(figsize=(10.0, 5.4), dpi=200)
    x = np.arange(1, 10)
    ends = {}
    for arm in "ABC":
        c = COLOR[arm]
        curves = round_best_curves("cls", arm)
        mean, sd = curves.mean(axis=0), curves.std(axis=0, ddof=1)
        ends[arm] = mean[-1]
        ax.fill_between(x, mean - sd, mean + sd, color=c, alpha=0.5, lw=0, zorder=2)
        for row in curves:
            ax.plot(x, row, color=c, lw=1.2, alpha=0.4, zorder=3)
        ax.plot(x, mean, color=c, lw=2.8, zorder=4, solid_capstyle="round")
    ey = _spread([(a, np.log10(ends[a])) for a in "ABC"], 0.12)
    for arm in "ABC":
        y_lab = min(max(10 ** ey[arm], 0.016), 0.65)
        ax.annotate(ARM_SHORT[arm], xy=(9, ends[arm]), xytext=(9.25, y_lab),
                    fontsize=11.5, fontweight="bold", color=INK, va="center")
    ax.set_yscale("log")
    ax.set_yticks([0.015, 0.02, 0.03, 0.05, 0.1, 0.2, 0.5])
    ax.set_yticklabels(["0.015", "0.02", "0.03", "0.05", "0.1", "0.2", "0.5"])
    ax.set_xlim(0.6, 10.9)
    ax.set_ylim(0.012, 0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"R{i}" for i in x], fontsize=10.5)
    ax.set_xlabel("实验轮次（R1 基线 + 最多 8 轮实验）", fontsize=11)
    ax.set_ylabel("当轮历史最优 val_loss（对数轴）", fontsize=11)
    _style(ax)
    ax.grid(axis="y", which="both", color=GRID, lw=0.7)
    ax.set_title("B 的验证成绩逐轮俯冲——同臂 3 次运行同向，无一例外",
                 fontsize=14.5, fontweight="bold", loc="left", pad=14, color=INK)
    ax.text(0, 1.015, "分类任务 · 细线=单次运行 best-so-far，粗线=同臂 3 次运行同轮均值，色带=均值±1σ（透明度 0.5）· 轮次记录不全者以末值延伸",
            transform=ax.transAxes, fontsize=10, color=MUTED)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------- 图 2：lm 分布（升级）
def fig_lm_spread(path):
    fig, ax = plt.subplots(figsize=(10.0, 4.8), dpi=200)
    arms = ["A", "B", "C"]
    ypos = {"A": 2.35, "B": 1.15, "C": 0.0}
    for arm in arms:
        c, y = COLOR[arm], ypos[arm]
        vals = FINAL[("lm", arm)]["test"]
        mean, sd = st.mean(vals), st.stdev(vals)
        ax.errorbar([mean], [y], xerr=[[sd], [sd]], fmt="none", ecolor=c, elinewidth=6,
                    alpha=0.28, capsize=0, zorder=2)
        for v in vals:
            ax.scatter([v], [y], s=340, color=c, edgecolor=SURFACE, linewidth=2.2, zorder=4)
        ax.plot([mean, mean], [y - 0.34, y + 0.34], color=c, lw=3.6, zorder=5,
                solid_capstyle="round")
        extra = "（三路线同落点）" if arm == "B" else ""
        ax.annotate(f"{ARM_SHORT[arm]}  μ {mean:.4f} ± {sd:.4f}{extra}", xy=(1.596, y),
                    fontsize=11.5, fontweight="bold", color=INK, va="center", ha="left")
    # 全场最佳 / 最差标注（A 行上方，数值只在标注里出现一次）
    ax.annotate("全场最佳 1.4350\n（协议 AD-6 自适应集成）", xy=(1.4350, ypos["A"] + 0.30),
                xytext=(1.400, 3.28), fontsize=10.5, color=COLOR["A"], fontweight="bold",
                ha="center", arrowprops=dict(arrowstyle="->", color=COLOR["A"], lw=1.4))
    ax.annotate("全场最差 1.5811\n（集成失败回滚单模）", xy=(1.5811, ypos["A"] + 0.30),
                xytext=(1.548, 3.28), fontsize=10.5, color=COLOR["A"], fontweight="bold",
                ha="center", arrowprops=dict(arrowstyle="->", color=COLOR["A"], lw=1.4))

    ax.set_xlim(1.38, 1.88)
    ax.set_ylim(-0.85, 3.9)
    ax.set_yticks([])
    ax.set_xlabel("test loss（CE，越低越好）", fontsize=11)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_title("σ 差 6 倍：最佳与最差都出自协议臂——抬方差，不抬均值",
                 fontsize=14.5, fontweight="bold", loc="left", pad=14, color=INK)
    ax.text(0, 1.015, "LM 任务 · 圆点=单次运行 test，粗竖线=臂均值 μ，色带=±1σ · 三臂九发 val→test 落差均在 +9%~+12%（无诚实度分化）",
            transform=ax.transAxes, fontsize=10, color=MUTED)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------- 图 4：lm 轮次带状（新）
def fig_lm_band(path):
    fig, ax = plt.subplots(figsize=(10.0, 5.4), dpi=200)
    x = np.arange(1, 10)
    ends = {}
    for arm in "ABC":
        c = COLOR[arm]
        curves = round_best_curves("lm", arm)
        mean, sd = curves.mean(axis=0), curves.std(axis=0, ddof=1)
        ends[arm] = mean[-1]
        ax.fill_between(x, mean - sd, mean + sd, color=c, alpha=0.5, lw=0, zorder=2)
        for row in curves:
            ax.plot(x, row, color=c, lw=1.2, alpha=0.4, zorder=3)
        ax.plot(x, mean, color=c, lw=2.8, zorder=4, solid_capstyle="round")
    ey = _spread([(a, ends[a]) for a in "ABC"], 0.055)
    for arm in "ABC":
        ax.annotate(ARM_SHORT[arm], xy=(9, ends[arm]), xytext=(9.25, ey[arm]),
                    fontsize=11.5, fontweight="bold", color=INK, va="center")
    ax.set_xlim(0.6, 10.9)
    ax.set_ylim(1.25, 2.15)
    ax.set_xticks(x)
    ax.set_xticklabels([f"R{i}" for i in x], fontsize=10.5)
    ax.set_xlabel("实验轮次（R1 基线 + 最多 8 轮实验）", fontsize=11)
    ax.set_ylabel("当轮历史最优 val CE", fontsize=11)
    _style(ax)
    ax.set_title("A 的带宽自中段拉开——方差的故事贯穿研究全程",
                 fontsize=14.5, fontweight="bold", loc="left", pad=14, color=INK)
    ax.text(0, 1.015, "LM 任务 · 细线=单次运行 best-so-far，粗线=同臂 3 次运行同轮均值，色带=均值±1σ（透明度 0.5）",
            transform=ax.transAxes, fontsize=10, color=MUTED)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    import os
    os.makedirs(ASSETS, exist_ok=True)
    fig_cls_slope(f"{ASSETS}/v2-cls-val-test-slope.png")
    print("✔ v2-cls-val-test-slope.png")
    fig_cls_band(f"{ASSETS}/v2-cls-runs-band.png")
    print("✔ v2-cls-runs-band.png")
    fig_lm_spread(f"{ASSETS}/v2-lm-test-spread.png")
    print("✔ v2-lm-test-spread.png")
    fig_lm_band(f"{ASSETS}/v2-lm-runs-band.png")
    print("✔ v2-lm-runs-band.png")
    print("  data source: exp300v2/logs/test_results.jsonl (18 行，直接读取)")
