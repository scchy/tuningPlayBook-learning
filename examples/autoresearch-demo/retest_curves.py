#!/usr/bin/env python3
"""retest_curves.py — 统一复测轨迹带状图生成器（run-viz 配套工具）。

输入：cls300/lm300 各臂 5 次复测日志（logs/test_{arm}_run{1..5}.log；
cls300/A 的 train.py 只打成员摘要，轨迹由 eval_curve.py 补采至
logs/curve_A_run{1..5}.log，CURVE: 行）。

处理：按墙钟秒重采样（LOCF，1s 网格）→ 每臂跨 5 次运行求均值与样本 σ
(ddof=1) → 输出 run-viz 风格的静态 SVG 片段（均值折线 + ±1σ 色带）。

输出：working/retest-band-{cls,lm}.svg 与 working/retest-band-stats.json。

注意：曲线是训练现场 agent 看到的 val_loss（当前成员/当前步），不是收尾
发布口径（best-ckpt / 集成）——口径数值以 RESULTS.md / test_results.jsonl
为准，图注另有说明。
"""
import json
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))

# 各臂日志行的 (val, t_s) 提取模式
PATTERNS = {
    ("cls300", "A"): re.compile(r"^CURVE: ([0-9.]+) ([0-9.]+)"),
    ("cls300", "B"): re.compile(
        r"\[m\d+\] ep\d+: val_loss=([0-9.]+) val_acc=[0-9.]+ best=[0-9.]+ \(([0-9.]+)s\)"),
    ("cls300", "C"): re.compile(
        r"\[m\d+/ks\d+\] epoch \d+: val_loss=([0-9.]+) \(([0-9.]+)s\)"),
    ("lm300", "A"): re.compile(r"^step \d+: val_loss=([0-9.]+) bpb=[0-9.]+ \(([0-9.]+)s\)"),
    ("lm300", "B"): re.compile(
        r"^m\d+ step \d+: train=[0-9.]+ val_loss=([0-9.]+) lr=[0-9.e+-]+ \(([0-9.]+)s\)"),
    ("lm300", "C"): re.compile(
        r"^step \d+: train=[0-9.]+ lr=[0-9.e+-]+ gn=[0-9.]+ val=([0-9.]+) bpb=[0-9.]+ "
        r"best=[0-9.]+@\d+ \(([0-9.]+)s\)"),
}
LOGFILE = {("cls300", "A"): "curve_A_run{i}.log"}
DEFAULT_LOG = "test_{arm}_run{i}.log"
T_MAX, DT = 300, 1.0  # 墙钟网格

ARMS = ["A", "B", "C"]
ARM_COLOR = {"A": "var(--accent)", "B": "var(--accent-2)", "C": "var(--good)"}
ARM_NAME = {"A": "A · 3 技能", "B": "B · 无技能", "C": "C · 仅 fast-dl"}


def parse_run(task, arm, path):
    """返回 [(t, val), ...]；cls300/A 额外裁掉收尾评估爆发（最后一个
    'member N:' 摘要行之后的 CURVE 点——那是 16 个成员终评 + 集成评估，
    不属于训练现场轨迹）。"""
    pat = PATTERNS[(task, arm)]
    pts, member_marker = [], None
    with open(path, errors="replace") as f:
        for line in f:
            if task == "cls300" and arm == "A":
                if line.startswith("member "):
                    member_marker = True  # 出现过摘要；但 CURVE 与摘要交错，改用下法
                m = pat.match(line)
                if m:
                    pts.append((float(m.group(1)), float(m.group(2))))
                continue
            m = pat.search(line)
            if m:
                pts.append((float(m.group(2)), float(m.group(1))))
    if task == "cls300" and arm == "A" and pts:
        # 收尾爆发特征：最后一秒内密集成簇的评估点。找最后一个"大间隔前"的点：
        # 从尾往前，遇到与前一点间隔 < 0.05s 的连续簇一并归为爆发，直至出现
        # 间隔 >= 0.05s 的边界（训练期每 epoch 评估间隔 >> 0.05s）。
        i = len(pts) - 1
        while i > 0 and pts[i][0] - pts[i - 1][0] < 0.05:
            i -= 1
        pts = pts[:i + 1]
    return sorted(pts)


def resample(pts):
    """LOCF 到 1s 网格，返回 {t:int -> v}。"""
    out, idx, cur = {}, 0, None
    for t in range(int(T_MAX) + 1):
        while idx < len(pts) and pts[idx][0] <= t:
            cur = pts[idx][1]
            idx += 1
        if cur is not None:
            out[t] = cur
    return out


def mean_std(runs):
    """runs: 5 个 {t->v}。返回 ts, mean[], std[]（每 t 只统计有值的运行）。"""
    ts = sorted(set().union(*[set(r) for r in runs]))
    mean, std = [], []
    for t in ts:
        vs = [r[t] for r in runs if t in r]
        n = len(vs)
        mu = sum(vs) / n
        sd = math.sqrt(sum((v - mu) ** 2 for v in vs) / (n - 1)) if n > 1 else 0.0
        mean.append(mu)
        std.append(sd)
    return ts, mean, std


# ---------- SVG（run-viz 风格：720→840 宽，右侧直接标注避让） ----------

W, H = 840, 300
PL, PR, PT, PB = 64, 656, 24, 252


def ymap_cls(v):
    lo, hi = math.log(0.025), math.log(1.5)
    v = min(max(v, 0.025), 1.5)
    return PT + (hi - math.log(v)) / (hi - lo) * (PB - PT)


def ymap_lm(v):
    lo, hi = 1.3, 2.6
    v = min(max(v, lo), hi)
    return PT + (hi - v) / (hi - lo) * (PB - PT)


YTICKS_CLS = [0.03, 0.05, 0.1, 0.2, 0.5, 1.0]
YTICKS_LM = [1.4, 1.8, 2.2, 2.6]


def fmt_v(v):
    return f"{v:.4f}" if v < 0.1 else f"{v:.3f}" if v < 1 else f"{v:.2f}"


def svg_task(task, stats):
    ymap = ymap_cls if task == "cls300" else ymap_lm
    yticks = YTICKS_CLS if task == "cls300" else YTICKS_LM
    s = [f'<div class="chart-box"><svg viewBox="0 0 {W} {H}" role="img" '
         f'font-family="\'JetBrains Mono\',\'Cascadia Mono\',monospace">']
    for tv in yticks:
        y = ymap(tv)
        s.append(f'  <line x1="{PL}" y1="{y:.1f}" x2="{PR}" y2="{y:.1f}" '
                 f'stroke="var(--grid)" stroke-width="1"/>')
        s.append(f'  <text x="{PL - 8}" y="{y + 3.5:.1f}" text-anchor="end" '
                 f'font-size="10.5" fill="var(--muted)">{tv:g}</text>')
    s.append(f'  <line x1="{PL}" y1="{PB}" x2="{PR}" y2="{PB}" '
             f'stroke="var(--axis)" stroke-width="1"/>')
    for t in range(0, 301, 60):
        x = PL + t / 300 * (PR - PL)
        s.append(f'  <text x="{x:.1f}" y="{PB + 20}" text-anchor="middle" '
                 f'font-size="10" fill="var(--fg2)">{t}s</text>')
    s.append(f'  <text x="{PL}" y="{PB + 38}" font-size="10.5" '
             f'fill="var(--muted)">墙钟秒（300s 预算内，1s 网格 LOCF 重采样）</text>')
    s.append(f'  <text x="{PL}" y="16" font-size="10.5" fill="var(--muted)">val_loss'
             f'{"（对数轴）" if task == "cls300" else ""}—— 实线 = 5 次复测均值，色带 = ±1σ</text>')
    # 色带先画，线后画
    for arm in ARMS:
        if arm not in stats:
            continue
        ts, mu, sd = stats[arm]
        up = [ymap(m + d) for m, d in zip(mu, sd)]
        dn = [ymap(m - d) for m, d in zip(mu, sd)]
        pts = " ".join(f"{PL + t / 300 * (PR - PL):.1f},{y:.1f}"
                       for t, y in zip(ts[::2], up[::2]))
        pts += " " + " ".join(f"{PL + t / 300 * (PR - PL):.1f},{y:.1f}"
                              for t, y in zip(reversed(ts[::2]), reversed(dn[::2])))
        s.append(f'  <polygon points="{pts}" fill="{ARM_COLOR[arm]}" opacity=".14"/>')
    for arm in ARMS:
        if arm not in stats:
            continue
        ts, mu, sd = stats[arm]
        pts = " ".join(f"{PL + t / 300 * (PR - PL):.1f},{ymap(m):.1f}"
                       for t, m in zip(ts[::2], mu[::2]))
        s.append(f'  <polyline points="{pts}" fill="none" '
                 f'stroke="{ARM_COLOR[arm]}" stroke-width="2" opacity=".92"/>')
        xe, ye = PL + ts[-1] / 300 * (PR - PL), ymap(mu[-1])
        s.append(f'  <circle cx="{xe:.1f}" cy="{ye:.1f}" r="3.4" '
                 f'fill="{ARM_COLOR[arm]}"/>')
    # 直接标注（右侧，垂直避让 >= 14px）
    labels = []
    for arm in ARMS:
        if arm in stats:
            ts, mu, _ = stats[arm]
            labels.append([ymap(mu[-1]), f"{ARM_NAME[arm]} 末段 {fmt_v(mu[-1])}", arm])
    labels.sort()
    for i in range(1, len(labels)):
        if labels[i][0] - labels[i - 1][0] < 14:
            push = 14 - (labels[i][0] - labels[i - 1][0])
            labels[i - 1][0] -= push / 2
            labels[i][0] += push / 2
    for y, txt, arm in labels:
        s.append(f'  <text x="{PR + 10}" y="{y + 4:.1f}" font-size="11" '
                 f'font-weight="600" fill="{ARM_COLOR[arm]}">{txt}</text>')
    s.append("</svg></div>")
    return "\n".join(s)


def main():
    outdir = os.path.join(ROOT, "working")
    os.makedirs(outdir, exist_ok=True)
    all_stats, report = {}, {}
    for task in ("cls300", "lm300"):
        stats = {}
        for arm in ARMS:
            runs = []
            for i in range(1, 6):
                name = LOGFILE.get((task, arm), DEFAULT_LOG).format(arm=arm, i=i)
                p = os.path.join(ROOT, task, "logs", name)
                if not os.path.exists(p):
                    print(f"WARN: 缺 {p}，跳过 {task}/{arm}")
                    continue
                runs.append(resample(parse_run(task, arm, p)))
            if len(runs) < 2:
                print(f"WARN: {task}/{arm} 只有 {len(runs)} 条运行，不足画带")
                continue
            ts, mu, sd = mean_std(runs)
            stats[arm] = (ts, mu, sd)
            report[f"{task}/{arm}"] = {
                "runs": len(runs), "points": len(ts),
                "end_mean": round(mu[-1], 4), "end_std": round(sd[-1], 4),
                "min_mean": round(min(mu), 4),
            }
            print(f"{task}/{arm}: n={len(runs)} pts={len(ts)} "
                  f"末段 {mu[-1]:.4f} ±{sd[-1]:.4f}")
        all_stats[task] = {a: {"ts": t, "mean": [round(m, 5) for m in mm],
                               "std": [round(d, 5) for d in dd]}
                           for a, (t, mm, dd) in stats.items()}
        if stats:
            frag = svg_task(task, stats)
            short = "cls" if task == "cls300" else "lm"
            with open(os.path.join(outdir, f"retest-band-{short}.svg"), "w") as f:
                f.write(frag + "\n")
            print(f"-> working/retest-band-{short}.svg")
    with open(os.path.join(outdir, "retest-band-stats.json"), "w") as f:
        json.dump({"report": report, "stats": all_stats}, f, ensure_ascii=False, indent=1)
    print("-> working/retest-band-stats.json")


if __name__ == "__main__":
    main()
