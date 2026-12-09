#!/usr/bin/env python3
"""train.py — R7（最终轮）: 双 DeBERTa 时间退火集成（R6 情报的最优形态）。

单一实验目标（P3）：两个「时间线性退火至 0 + 零中途评估」的等强 DeBERTa 成员
等权平均，能否稳定达到/低于 0.0364（R6 成员2 的最佳锚点）？
证据链（AD-5 复合声明）：
- 完整 2ep 退火 >> 1.5ep 未完成退火（R6 m2=0.0364 / R4 m=0.0430 vs R6b m=0.0485/0.0674）；
- 中途评估开销 ~20% 吞吐（R6b 实测 6.7→4.7ips 漂移），挤掉训练步数——改为仅终点评估；
- LR 日程锚定墙钟（时间退火）而非步数，对 ips 漂移/评估开销鲁棒，保证退火完整；
- 等强成员平均有效（R6b 集成 0.0465 < 最佳成员 0.0485）。
变量：评估密度(0.25ep→仅终点) + 日程锚(步数→墙钟)；成员结构/seeds/其余 nuisance 沿用。
回滚点 snapshots/train_r6b.py。口径不变（EN-6）：终点值即 best-checkpoint（完全退火终点）。
"""
from __future__ import annotations

import json
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn

import prepare
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MEMBERS = [
    {"name": "microsoft/deberta-v3-base", "share": 0.50, "seed": 101,
     "lr": 2e-5, "wd": 0.01, "bs": 8, "max_len": 384, "eval_bs": 16},
    {"name": "microsoft/deberta-v3-base", "share": 0.50, "seed": 202,
     "lr": 2e-5, "wd": 0.01, "bs": 8, "max_len": 384, "eval_bs": 16},
]
WARMUP_FRAC, AMP = 0.06, True
RESERVE = 0.10          # 墙钟预留：双成员终点评估 + 集成评估 + finalize


def train_member(spec, texts, y_all, tr, va, device, deadline):
    t0 = time.time()
    budget = deadline - t0
    tok = AutoTokenizer.from_pretrained(spec["name"])
    enc = tok(texts, truncation=True, max_length=spec["max_len"])
    all_ids = [np.array(r, dtype=np.int64) for r in enc["input_ids"]]

    torch.manual_seed(spec["seed"])
    model = AutoModelForSequenceClassification.from_pretrained(
        spec["name"], num_labels=len(prepare.CATEGORIES)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=spec["lr"],
                            weight_decay=spec["wd"])
    lossfn = nn.CrossEntropyLoss()

    n_tr, bs = len(tr), spec["bs"]
    warmup_s = WARMUP_FRAC * budget

    def make_batch(ix):
        rows = [all_ids[i] for i in ix]
        L = max(len(r) for r in rows)
        x = np.zeros((len(rows), L), dtype=np.int64)
        m = np.zeros((len(rows), L), dtype=np.int64)
        for j, r in enumerate(rows):
            x[j, :len(r)] = r
            m[j, :len(r)] = 1
        return (torch.from_numpy(x).to(device), torch.from_numpy(m).to(device),
                torch.from_numpy(y_all[ix]).to(device))

    @torch.no_grad()
    def evaluate(ix):
        model.eval()
        tot, correct, n = 0.0, 0, 0
        lf = nn.CrossEntropyLoss(reduction="sum")
        for b0 in range(0, len(ix), spec["eval_bs"]):
            x, m, y = make_batch(ix[b0:b0 + spec["eval_bs"]])
            with torch.autocast("cuda", torch.bfloat16, enabled=AMP):
                logits = model(input_ids=x, attention_mask=m).logits
            tot += float(lf(logits.float(), y))
            correct += int((logits.argmax(1) == y).sum())
            n += len(y)
        model.train()
        return tot / n, correct / n

    steps = 0
    rng = np.random.RandomState(spec["seed"])
    stop = False
    while not stop:
        perm = rng.permutation(n_tr)
        for b0 in range(0, n_tr, bs):
            el = time.time() - t0
            if el >= budget:
                stop = True
                break
            # 时间锚定日程：warmup 线性升，之后线性衰减至 0（终点恰在 deadline）
            if el < warmup_s:
                cur = spec["lr"] * el / warmup_s
            else:
                cur = spec["lr"] * max(0.0, 1.0 - (el - warmup_s)
                                       / (budget - warmup_s))
            for g in opt.param_groups:
                g["lr"] = cur
            x, m, y = make_batch(tr[perm[b0:b0 + bs]])
            with torch.autocast("cuda", torch.bfloat16, enabled=AMP):
                logits = model(input_ids=x, attention_mask=m).logits
            loss = lossfn(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            steps += 1
        # epoch 边界不评估、不停——直到时间预算耗尽（退火由时间保证完整）

    vl, va_ = evaluate(va)          # 终点评估（完全退火后的最终权重）
    print(json.dumps({"member": spec["name"], "seed": spec["seed"],
                      "final_val_loss": round(vl, 6),
                      "final_val_acc": round(va_, 4), "steps": steps,
                      "seconds": round(time.time() - t0, 1)}), flush=True)
    del opt
    torch.cuda.empty_cache()
    return model, tok


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ids, labels, _, _ = prepare.load_all()
    tr, va, _ = prepare.split()
    texts = [str(t) for t in prepare.texts()]

    t_start = time.time()
    total_budget = prepare.TIME_BUDGET_SECONDS * (1 - RESERVE)
    trained = []
    for k, spec in enumerate(MEMBERS):
        deadline = t_start + total_budget * sum(m["share"]
                                                for m in MEMBERS[:k + 1])
        model, tok = train_member(spec, texts, labels, tr, va, device, deadline)
        trained.append((spec, model, tok))

    @torch.no_grad()
    def ensemble_probs(texts_in):
        per = []
        for spec, model, tok in trained:
            model.eval()
            chunks = []
            for i in range(0, len(texts_in), 32):
                e = tok(texts_in[i:i + 32], truncation=True,
                        max_length=spec["max_len"], padding=True,
                        return_tensors="pt").to(device)
                with torch.autocast("cuda", torch.bfloat16, enabled=AMP):
                    logits = model(**e).logits
                chunks.append(torch.softmax(logits.float(), 1).cpu())
            per.append(torch.cat(chunks))
        return torch.stack(per).mean(0)

    yv = labels[va]
    probs = ensemble_probs([texts[i] for i in va]).numpy()
    ens_loss = float(-np.log(np.clip(
        probs[np.arange(len(yv)), yv], 1e-12, 1.0)).mean())
    acc = float((probs.argmax(1) == yv).mean())
    print(json.dumps({"round": 7, "ensemble_val_loss": round(ens_loss, 6),
                      "ensemble_val_acc": round(acc, 4),
                      "seconds": round(time.time() - t_start, 1)}), flush=True)

    def predict_fn(texts_in):
        return ensemble_probs(texts_in).numpy()

    prepare.finalize(predict_fn)


if __name__ == "__main__":
    main()
