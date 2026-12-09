# -*- coding: utf-8 -*-
"""v2_figures.py — exp300v2（隔离重跑，n=3/臂）文章配图。

数据源：/home/scc/sccWork/exp300v2-harness/logs/test_results.jsonl（18/18，
ALL_DONE 2026-12-09 04:01）。为保证仓库自包含，18 行数据内嵌于此，
口径 = harness 统一重训评测（最终 train.py 重跑一次，val/test 双评）。

输出：
  writing/assets/v2-cls-val-test-slope.png   图1 分类任务 val→test 斜率图
  writing/assets/v2-lm-test-spread.png       图2 LM 任务 test 分布图

调色板（dataviz 技能默认三槽，已过 validate_palette.js，light 模式）：
  A=蓝 #2a78d6  B=橙 #eb6834  C=青绿 #1baf7a（对 surface 对比度 2.74 → 以
  直接标注补偿；全图臂名直接标注，不依赖裸颜色区分）
"""
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- 数据（test_results.jsonl 全量内嵌）----
CLS = {  # arm -> [(val_loss, test_loss) x3 runs]
    "A": [(0.0426, 0.0350), (0.0550, 0.0337), (0.0410, 0.0544)],
    "B": [(0.0214, 0.0404), (0.0155, 0.0402), (0.0248, 0.0431)],
    "C": [(0.0630, 0.0499), (0.0296, 0.0464), (0.0411, 0.0628)],
}
LM = {  # arm -> [test_loss x3 runs]
    "A": [1.5811, 1.4350, 1.5263],
    "B": [1.4690, 1.4605, 1.4839],
    "C": [1.4762, 1.4716, 1.5503],
}
ARM_NAME = {"A": "A 协议+性能技能", "B": "B 无技能", "C": "C 仅性能技能"}
COLOR = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a"}

INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e4e0", "#fcfcfb"
plt.rcParams.update({
    "font.family": "Noto Sans CJK JP",
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "text.color": INK,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.unicode_minus": False,
})


def _spread(labels, min_gap):
    """把一组 (key, y) 标签在垂直方向推开至少 min_gap，返回 key->新 y。"""
    ys = {k: y for k, y in labels}
    for _ in range(50):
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


def fig_cls_slope(path):
    """图1：分类任务 val→test。B（橙）全员大幅上跳 = val 虚低；A（蓝）均值持平略降。"""
    fig, ax = plt.subplots(figsize=(8.0, 4.6), dpi=200)
    x_val, x_test = 0.06, 0.94
    means = {a: (st.mean(p[0] for p in CLS[a]), st.mean(p[1] for p in CLS[a]))
             for a in ("A", "B", "C")}
    # 右/左两侧标签防碰撞（A/B 均值几乎重合）
    right_y = _spread([(a, means[a][1]) for a in ("A", "B", "C")], 0.009)
    left_y = _spread([(a, means[a][0]) for a in ("A", "B", "C")], 0.007)
    for arm in ("A", "B", "C"):
        c = COLOR[arm]
        for v, t in CLS[arm]:
            ax.plot([x_val, x_test], [v, t], color=c, lw=1.4, alpha=0.45,
                    solid_capstyle="round", zorder=2)
            ax.scatter([x_val, x_test], [v, t], s=14, color=c, alpha=0.45,
                       zorder=3, edgecolors="none")
        vm, tm = means[arm]
        ax.plot([x_val, x_test], [vm, tm], color=c, lw=2.6, zorder=4,
                solid_capstyle="round")
        ax.scatter([x_val, x_test], [vm, tm], s=44, color=c, zorder=5,
                   edgecolors=SURFACE, linewidths=1.5)
        gap = (tm - vm) / vm * 100
        ly = right_y[arm]
        if abs(ly - tm) > 0.0005:  # 被推开时画一小段引线
            ax.plot([x_test + 0.012, x_test + 0.045], [tm, ly], color=INK2,
                    lw=0.8, zorder=4)
        ax.text(x_test + 0.055, ly, f"{ARM_NAME[arm]}\n{tm:.4f}",
                va="center", ha="left", fontsize=9.5, color=INK, linespacing=1.4)
        ax.text(x_val - 0.025, left_y[arm], f"{vm:.4f}", va="center", ha="right",
                fontsize=9.5, color=INK)
        # 落差标注（次级墨色，不在Series色上写正文）
        ax.text((x_val + x_test) / 2, (vm + tm) / 2 + (0.0035 if arm == "B" else -0.0045),
                f"{gap:+.0f}%", ha="center", fontsize=10, color=INK2, style="italic")
    ax.text(x_val, 0.072, "val（统一重训）", ha="center", fontsize=11, color=INK2)
    ax.text(x_test, 0.072, "test（从未触碰）", ha="center", fontsize=11, color=INK)
    ax.set_xlim(-0.10, 1.34)
    ax.set_ylim(0.005, 0.076)
    ax.set_xticks([])
    ax.tick_params(axis="y", labelsize=9)
    ax.set_ylabel("loss（越低越好）", fontsize=10)
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title("分类任务：无技能臂 B 的验证集成绩虚低 100%，协议臂 A 的验证集是诚实的",
                 fontsize=12.5, color=INK, pad=14, loc="left")
    ax.text(0, 0, "细线 = 3 次独立运行 · 粗线 = 臂均值 · 数据：exp300v2 统一重训评测（n=3/臂）",
            transform=ax.transAxes, fontsize=8.5, color=INK2, va="bottom")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def fig_lm_spread(path):
    """图2：LM 任务 test。A（蓝）同时握着全场最佳与最差，跨度 ~6×B；B（橙）极稳。"""
    fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=200)
    xs = {"A": 0, "B": 1, "C": 2}
    for arm in ("A", "B", "C"):
        c, x = COLOR[arm], xs[arm]
        ys = LM[arm]
        ax.scatter([x] * 3, ys, s=52, color=c, zorder=4, alpha=0.9,
                   edgecolors=SURFACE, linewidths=1.5)
        m, s = st.mean(ys), st.stdev(ys)
        ax.vlines(x, m - s, m + s, color=c, lw=1.6, alpha=0.55, zorder=2)
        ax.hlines(m, x - 0.16, x + 0.16, color=c, lw=2.6, zorder=5)
        ax.text(x + 0.20, m, f"均值 {m:.4f}\n±{s:.4f}", va="center",
                fontsize=9.5, color=INK, linespacing=1.4)
        lab_y = _spread(list(enumerate(ys, 1)), 0.009)  # run 值标签防碰撞
        for run, y in enumerate(ys, 1):
            ax.text(x - 0.115, lab_y[run], f"{y:.4f}", va="center", ha="right",
                    fontsize=8.5, color=INK2)
    ax.annotate("全场最佳 1.4350\n（A·run2，自适应集成 AD-6）", xy=(0.055, 1.4350),
                xytext=(0.30, 1.4180), fontsize=9.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.9))
    ax.annotate("全场最差 1.5811\n（A·run1，集成尝试被回滚）", xy=(0.055, 1.5811),
                xytext=(0.30, 1.5780), fontsize=9.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.9))
    ax.set_xticks([xs[a] for a in ("A", "B", "C")])
    ax.set_xticklabels([ARM_NAME[a] for a in ("A", "B", "C")], fontsize=10.5)
    ax.set_xlim(-0.55, 2.85)
    ax.set_ylim(1.40, 1.62)
    ax.tick_params(axis="y", labelsize=9)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("test loss（越低越好）", fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title("LM 任务：协议臂 A 抬高方差而非均值——最佳与最差都出自它（n=3/臂）",
                 fontsize=12.5, color=INK, pad=14, loc="left")
    ax.text(0, 0, "圆点 = 3 次独立运行的 test · 横线 = 臂均值 · 竖线 = ±1σ",
            transform=ax.transAxes, fontsize=8.5, color=INK2, va="bottom")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    import os
    out = os.path.join(os.path.dirname(__file__), "..", "..", "writing", "assets")
    fig_cls_slope(os.path.normpath(os.path.join(out, "v2-cls-val-test-slope.png")))
    fig_lm_spread(os.path.normpath(os.path.join(out, "v2-lm-test-spread.png")))
    print("done")
