#!/usr/bin/env python3
"""quasi_random_search.py — 基于（随机移位）Halton 序列的准随机搜索采样器。

《Deep Learning Tuning Playbook》推荐：调参的**探索阶段**使用准随机搜索
（基于移位/加扰的低差异序列，arXiv:1706.03200），而非贝叶斯优化等自适应
黑箱算法。本工具零第三方依赖（仅 Python 标准库），供 agent / autoresearch
流水线直接调用。

用法（生成 16 组试验配置）::

    python3 tools/quasi_random_search.py --space space.json --n 16 --seed 42 --out trials.jsonl

space.json 示例::

    {
      "learning_rate": {"type": "loguniform", "low": 1e-4, "high": 1e-1},
      "momentum":      {"type": "uniform",     "low": 0.5,  "high": 0.99},
      "optimizer":     {"type": "choice",      "values": ["sgd", "adam"]},
      "warmup_steps":  {"type": "loguniform",  "low": 10,   "high": 10000, "q": 1},
      "beta1":         {"type": "uniform",     "low": 0.85, "high": 0.99,
                        "when": {"optimizer": ["adam"]}}
    }

参数类型：
    uniform      : [low, high) 均匀
    loguniform   : 对数尺度均匀（学习率等跨数量级参数必用）
    choice       : 枚举值
    randint      : [low, high] 整数
    q（可选）    : 量化步长，如 warmup_steps 只取 10/100/1000 可用 loguniform + q=1 再手动对齐

条件参数：带 "when" 的参数仅当指定超参数取到给定值时才出现在该次试验中
（对应 Playbook 的 conditional hyperparameters，如 Adam 的 beta1/beta2/epsilon）。

输出：JSONL，每行 {"trial": i, "params": {...}}。
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys

# ---------------------------------------------------------------- Halton 核心


def first_primes(n: int) -> list:
    """前 n 个素数（试除法，n 通常 < 50，足够）。"""
    ps: list = []
    c = 2
    while len(ps) < n:
        if all(c % p for p in ps if p * p <= c):
            ps.append(c)
        c += 1
    return ps


def radical_inverse(base: int, i: int) -> float:
    """数论逆序映射：i 以 base 进制展开后镜像到小数点后。"""
    f, r = 1.0, 0.0
    while i > 0:
        f /= base
        r += f * (i % base)
        i //= base
    return r


class ShiftedHalton:
    """随机移位（randomly shifted）Halton 序列。

    对每一维加一个一次抽样的均匀随机偏移（mod 1）并跳过序列头部
    低质量区段，得到无偏且可复现的 RQMC 采样（seed 固定则序列固定）。
    """

    def __init__(self, dim: int, seed=None, skip: int = 64):
        self.bases = first_primes(dim)
        self.rng = random.Random(seed)
        self.shift = [self.rng.random() for _ in range(dim)]
        self.i = skip

    def next(self) -> list:
        self.i += 1
        return [
            (radical_inverse(b, self.i) + s) % 1.0
            for b, s in zip(self.bases, self.shift)
        ]


# ---------------------------------------------------------------- 空间定义


def validate_space(space: dict) -> list:
    """校验搜索空间定义，返回按「无条件在前、有条件在后」排序的参数名列表。"""
    if not isinstance(space, dict) or not space:
        raise ValueError("search space 必须是非空 JSON 对象")
    names = list(space.keys())
    unconditional = [k for k in names if "when" not in space[k]]
    conditional = [k for k in names if "when" in space[k]]

    for k in names:
        spec = space[k]
        t = spec.get("type")
        if t not in ("uniform", "loguniform", "choice", "randint"):
            raise ValueError(f"[{k}] 未知类型 {t!r}")
        if t in ("uniform", "loguniform", "randint"):
            if not ("low" in spec and "high" in spec):
                raise ValueError(f"[{k}] 需要 low/high")
            if spec["high"] <= spec["low"]:
                raise ValueError(f"[{k}] 需要 high > low")
            if t == "loguniform" and spec["low"] <= 0:
                raise ValueError(f"[{k}] loguniform 需要 low > 0")
        if t == "choice" and not spec.get("values"):
            raise ValueError(f"[{k}] choice 需要非空 values")
        if "when" in spec:
            dep = spec["when"]
            if not isinstance(dep, dict) or len(dep) != 1:
                raise ValueError(f"[{k}] when 形如 {{\"param\": [允许值]}}")
            (dep_name, dep_vals), = dep.items()
            if dep_name not in unconditional:
                raise ValueError(f"[{k}] when 依赖的 {dep_name!r} 必须存在且自身无条件")
            allowed = space[dep_name].get("values", [])
            if not set(dep_vals) <= set(allowed):
                raise ValueError(f"[{k}] when 值 {dep_vals} 不在 {dep_name} 的取值内")
    return unconditional + conditional


def sample_value(spec: dict, u: float):
    """把一个 (0,1) 均匀样本映射为该参数类型的取值。"""
    t = spec["type"]
    if t == "choice":
        vals = spec["values"]
        return vals[min(int(u * len(vals)), len(vals) - 1)]
    if t == "randint":
        span = spec["high"] - spec["low"] + 1
        return spec["low"] + min(int(u * span), span - 1)
    lo, hi = float(spec["low"]), float(spec["high"])
    if t == "loguniform":
        v = math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
    else:
        v = lo + u * (hi - lo)
    q = spec.get("q")
    if q:
        v = round(v / q) * q
        v = min(max(v, lo), hi)
    return v


def condition_met(spec: dict, assigned: dict) -> bool:
    (dep_name, dep_vals), = spec["when"].items()
    got = assigned.get(dep_name)
    return got in dep_vals or got in (dep_vals if isinstance(dep_vals, list) else [dep_vals])


def generate(space: dict, n: int, seed=None, skip: int = 64) -> list:
    """生成 n 个试验配置（dict 列表）。"""
    ordered = validate_space(space)
    halton = ShiftedHalton(len(ordered), seed=seed, skip=skip)
    trials = []
    for idx in range(1, n + 1):
        us = halton.next()
        assigned = {}
        # 先采样并赋值全部无条件参数（用其维度的 u）
        for name, u in zip(ordered, us):
            if "when" not in space[name]:
                assigned[name] = sample_value(space[name], u)
        # 再按条件决定有条件参数是否纳入
        for name, u in zip(ordered, us):
            if "when" in space[name] and condition_met(space[name], assigned):
                assigned[name] = sample_value(space[name], u)
        trials.append({"trial": idx, "params": assigned})
    return trials


# ---------------------------------------------------------------- CLI


DEMO_SPACE = {
    "learning_rate": {"type": "loguniform", "low": 1e-4, "high": 1e-1},
    "momentum": {"type": "uniform", "low": 0.5, "high": 0.99},
    "optimizer": {"type": "choice", "values": ["sgd", "adam"]},
    "warmup_steps": {"type": "loguniform", "low": 10, "high": 10000, "q": 1},
    "beta1": {"type": "uniform", "low": 0.85, "high": 0.99,
              "when": {"optimizer": ["adam"]}},
}


def selftest() -> bool:
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("  PASS " if cond else "  FAIL ") + msg)
        ok = ok and cond

    space = DEMO_SPACE
    trials = generate(space, 512, seed=7)
    check(len(trials) == 512, "生成 512 个试验")
    lrs = [t["params"]["learning_rate"] for t in trials]
    check(all(1e-4 <= v < 1e-1 for v in lrs), "loguniform 全部落在 [1e-4, 1e-1)")
    check(any(v < 1e-3 for v in lrs) and any(v > 1e-2 for v in lrs),
          "对数尺度覆盖多个数量级")
    moms = [t["params"]["momentum"] for t in trials]
    mlo, mhi = DEMO_SPACE["momentum"]["low"], DEMO_SPACE["momentum"]["high"]
    check(abs(sum(moms) / len(moms) - (mlo + mhi) / 2) < 0.02,
          "uniform 均值接近区间中点")
    opts = [t["params"]["optimizer"] for t in trials]
    frac_sgd = opts.count("sgd") / len(opts)
    check(0.35 < frac_sgd < 0.65, "choice 采样大致均衡")
    cond_ok = all(("beta1" in t["params"]) == (t["params"]["optimizer"] == "adam")
                  for t in trials)
    check(cond_ok, "条件参数 beta1 仅在 optimizer=adam 时出现")
    warm = [t["params"]["warmup_steps"] for t in trials]
    check(all(float(v).is_integer() for v in warm), "q=1 量化输出为整数")
    again = generate(space, 512, seed=7)
    check(again == trials, "相同 seed 结果完全一致（可复现）")
    other = generate(space, 512, seed=8)
    check(other != trials, "不同 seed 结果不同")
    # 均匀性粗检：一维投影各桶计数不应过偏
    bins = [0] * 8
    for t in trials:
        u = (t["params"]["momentum"] - 0.5) / 0.49
        bins[min(int(u * 8), 7)] += 1
    check(max(bins) / min(bins) < 1.6, "一维投影分桶计数均衡（低差异）")
    print("SELFTEST:", "PASS" if ok else "FAIL")
    return ok


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description="准随机搜索采样器（shifted Halton，零依赖）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("用法")[0] if __doc__ else None,
    )
    p.add_argument("--space", help="搜索空间 JSON 文件路径")
    p.add_argument("--n", type=int, default=16, help="试验数（默认 16）")
    p.add_argument("--seed", type=int, default=None, help="随机移位种子（固定则可复现）")
    p.add_argument("--skip", type=int, default=64, help="跳过序列头部点数（默认 64）")
    p.add_argument("--out", default="-", help="输出 JSONL 路径，- 表示 stdout")
    p.add_argument("--demo", action="store_true", help="用内置示例空间跑一次")
    p.add_argument("--print-space", action="store_true",
                   help="（配合 --demo）把示例空间打印为 JSON")
    p.add_argument("--selftest", action="store_true", help="运行内置自检")
    args = p.parse_args(argv)

    if args.selftest:
        return 0 if selftest() else 1
    if args.print_space:
        json.dump(DEMO_SPACE, sys.stdout, ensure_ascii=False, indent=2)
        print()
        return 0

    if args.demo:
        space, src = DEMO_SPACE, "(built-in demo)"
    elif args.space:
        with open(args.space, "r", encoding="utf-8") as f:
            space, src = json.load(f), args.space
    else:
        p.error("需要 --space FILE、--demo 或 --selftest 之一")

    trials = generate(space, args.n, seed=args.seed, skip=args.skip)
    out = sys.stdout if args.out == "-" else open(args.out, "w", encoding="utf-8")
    try:
        for t in trials:
            out.write(json.dumps(t, ensure_ascii=False) + "\n")
    finally:
        if out is not sys.stdout:
            out.close()
    sys.stderr.write(
        f"[quasi_random_search] space={src} n={args.n} seed={args.seed} "
        f"skip={args.skip} -> {args.out}\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
