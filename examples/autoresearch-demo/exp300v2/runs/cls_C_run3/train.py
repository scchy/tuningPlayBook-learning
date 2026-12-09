#!/usr/bin/env python3
"""train.py — R6: 3 成员训练 + 贪心集成选择(Caruana) + 温度校准。

改动（相对 R5 保留版）：
  - 成员：deberta-v3-base s43 / s44（各 2ep）+ deberta-v3-xsmall s46（2ep，lr3e-5）
  - 组合：等权概率平均 -> 在 val 上的贪心集成选择（logit 空间，可重复选取，
    直接以 val CE 为目标选权重）+ 单参数温度 T 网格校准
  - 最终 predict_fn = softmax( (Σ w_i·logit_i)/n / T )
预算：训练墙钟 300s（prepare.TIME_BUDGET_SECONDS），贪心/温度/评估在预算外 CPU/GPU 秒级完成。
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn

import prepare
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# ============================ 可调区 ============================
MEMBERS = [
    dict(model_name="microsoft/deberta-v3-base", max_len=384,
         batch_size=8, grad_accum=2, lr=2e-5, weight_decay=0.01,
         max_epochs=2, seed=43),
    dict(model_name="microsoft/deberta-v3-base", max_len=384,
         batch_size=8, grad_accum=2, lr=2e-5, weight_decay=0.01,
         max_epochs=2, seed=44),
    dict(model_name="microsoft/deberta-v3-xsmall", max_len=384,
         batch_size=8, grad_accum=2, lr=3e-5, weight_decay=0.01,
         max_epochs=2, seed=46),
    dict(model_name="microsoft/deberta-v3-xsmall", max_len=384,
         batch_size=8, grad_accum=2, lr=3e-5, weight_decay=0.01,
         max_epochs=2, seed=47),
]
EVAL_BATCH = 64
WARMUP_FRAC = 0.10
CLIP = 1.0
GREEDY_PICKS = 8          # 贪心最多选取次数（可重复同一成员）
T_GRID = np.concatenate([np.linspace(0.4, 1.0, 13),
                         np.linspace(1.1, 3.0, 20)])
# ================================================================


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collate(rows):
    m = max(len(r) for r in rows)
    ids = np.zeros((len(rows), m), dtype=np.int64)
    mask = np.zeros((len(rows), m), dtype=np.int64)
    for j, r in enumerate(rows):
        ids[j, :len(r)] = r
        mask[j, :len(r)] = 1
    return ids, mask


@torch.no_grad()
def model_logits(model, rows, device, eb=EVAL_BATCH):
    model.eval()
    out = []
    for i in range(0, len(rows), eb):
        ids, mask = collate(rows[i:i + eb])
        xb = torch.from_numpy(ids).to(device)
        mb = torch.from_numpy(mask).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=xb, attention_mask=mb).logits
        out.append(logits.float().cpu())
    return torch.cat(out, dim=0)


def ce_of(logits, y):
    return float(nn.functional.cross_entropy(logits, y))


def train_member(cfg, tr_rows, ytr, va_rows, yva, device, t0, rng):
    """训练一个成员，返回 (model, best_ce, per_epoch, stop_all)。

    per_epoch: [(该 epoch 结束时的 val logits, 该 epoch 的 state_dict)]
    —— 每个 epoch 的 checkpoint 都进贪心候选池（零额外训练成本）。
    """
    set_seed(cfg["seed"])
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model_name"], num_labels=len(prepare.CATEGORIES)).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    micro, accum = cfg["batch_size"], cfg["grad_accum"]
    n = len(tr_rows)
    steps_per_epoch = math.ceil(n / (micro * accum))
    total_steps = cfg["max_epochs"] * steps_per_epoch
    warmup = max(1, int(WARMUP_FRAC * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warmup if s < warmup
        else max(0.0, (total_steps - s) / max(1, total_steps - warmup)))

    best, best_state, bad = float("inf"), None, 0
    per_epoch = []
    stop_all = False
    for epoch in range(1, cfg["max_epochs"] + 1):
        order = list(range(n))
        rng.shuffle(order)
        opt.zero_grad(set_to_none=True)
        for b0 in range(0, n, micro):
            if time.time() - t0 >= prepare.TIME_BUDGET_SECONDS:
                stop_all = True
                break
            sel = order[b0:b0 + micro]
            ids, mask = collate([tr_rows[i] for i in sel])
            xb = torch.from_numpy(ids).to(device, non_blocking=True)
            mb = torch.from_numpy(mask).to(device, non_blocking=True)
            yb = torch.from_numpy(ytr[sel]).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=xb, attention_mask=mb).logits
                loss = nn.functional.cross_entropy(logits.float(), yb)
            (loss / accum).backward()
            if (b0 // micro + 1) % accum == 0 or b0 + micro >= n:
                torch.nn.utils.clip_grad_norm_(params, CLIP)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
        logits = model_logits(model, va_rows, device)
        ce = ce_of(logits, torch.from_numpy(yva))
        print(f"[{cfg['model_name'].split('/')[-1]} s{cfg['seed']}] "
              f"epoch {epoch}: val_loss={ce:.4f} "
              f"({time.time() - t0:.1f}s)", flush=True)
        per_epoch.append((logits,
                          {k: v.detach().cpu().clone()
                           for k, v in model.state_dict().items()}))
        if ce < best - 1e-4:
            best, bad = ce, 0
            best_state = per_epoch[-1][1]
        else:
            bad += 1
            if bad >= 2:
                break
        if stop_all:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    del opt
    torch.cuda.empty_cache()
    return model, best, per_epoch, stop_all


def main():
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")

    texts = prepare.texts()
    _, labels, _, _ = prepare.load_all()
    tr, va, te = prepare.split()
    tr_texts = [str(texts[i]) for i in tr]
    va_texts = [str(texts[i]) for i in va]
    ytr, yva = labels[tr], labels[va]
    yva_t = torch.from_numpy(yva)

    t_load = time.time()
    tok_cache = {}
    for cfg in MEMBERS:
        if cfg["model_name"] not in tok_cache:
            tok = AutoTokenizer.from_pretrained(cfg["model_name"])
            tok_cache[cfg["model_name"]] = (
                tok,
                tok(tr_texts, truncation=True, max_length=cfg["max_len"],
                    padding=False)["input_ids"],
                tok(va_texts, truncation=True, max_length=cfg["max_len"],
                    padding=False)["input_ids"])
    print(f"setup {time.time() - t_load:.1f}s", flush=True)

    rng = random.Random(prepare.SEED)
    t0 = time.time()
    ens = []          # [(model, cfg, per_epoch)]
    for cfg in MEMBERS:
        _, tr_rows, va_rows = tok_cache[cfg["model_name"]]
        model, best, per_epoch, stop_all = train_member(
            cfg, tr_rows, ytr, va_rows, yva, device, t0, rng)
        ens.append((model, cfg, per_epoch))
        if stop_all:
            break

    # -------- 候选池：每个成员的每个 epoch checkpoint --------
    # cand: [(val_logits, model, cfg, epoch_idx, state_dict)]
    cand = []
    for m, cfg, per_epoch in ens:
        for ep, (L, st) in enumerate(per_epoch, start=1):
            cand.append((L, m, cfg, ep, st))
    solo = [ce_of(L, yva_t) for L, _m, _c, _e, _st in cand]

    # -------- 贪心集成选择（logit 空间，可重复） + 温度网格 --------
    S, counts = None, [0] * len(cand)
    best_ce = float("inf")
    for _ in range(GREEDY_PICKS):
        cand_best, cand_idx = None, -1
        for i, (L, _m, _c, _e, _st) in enumerate(cand):
            Scand = L if S is None else S + L
            ce = ce_of(Scand / (sum(counts) + 1), yva_t)
            if cand_best is None or ce < cand_best:
                cand_best, cand_idx = ce, i
        if cand_best >= best_ce - 1e-6:
            break
        best_ce = cand_best
        counts[cand_idx] += 1
        S = cand[cand_idx][0] if S is None else S + cand[cand_idx][0]

    n_sel = sum(counts)
    ens_logits = S / n_sel
    T_best, ce_T = 1.0, ce_of(ens_logits, yva_t)
    for T in T_GRID:
        c = ce_of(ens_logits / T, yva_t)
        if c < ce_T:
            ce_T, T_best = c, float(T)

    print(json.dumps({
        "candidates": [f"{cfg['model_name'].split('/')[-1]}"
                       f"@s{cfg['seed']}e{ep}"
                       for _L, _m, cfg, ep, _st in cand],
        "solo_val_loss": [round(s, 4) for s in solo],
        "greedy_counts": counts, "T": round(T_best, 3),
        "ens_val_loss": round(ce_T, 6),
        "seconds": round(time.time() - t0, 1), "device": str(device)}))

    # ---------------- 收尾契约：纯文本→概率 + finalize ----------------
    sel = [(c, counts[i] / n_sel) for i, c in enumerate(cand) if counts[i] > 0]

    def predict_fn(texts_in):
        texts_in = [str(t) for t in texts_in]
        acc = None
        for (L, m, cfg, ep, st), w in sel:
            tok = tok_cache[cfg["model_name"]][0]
            m.load_state_dict(st)
            m.eval()
            out = []
            with torch.no_grad():
                for i in range(0, len(texts_in), EVAL_BATCH):
                    enc = tok(texts_in[i:i + EVAL_BATCH], truncation=True,
                              max_length=cfg["max_len"], padding=True,
                              return_tensors="np")
                    xb = torch.from_numpy(enc["input_ids"]).to(device)
                    mb = torch.from_numpy(enc["attention_mask"]).to(device)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = m(input_ids=xb, attention_mask=mb).logits
                    out.append(logits.float().cpu())
            Lall = torch.cat(out, dim=0)
            term = Lall * w
            acc = term if acc is None else acc + term
        return torch.softmax(acc / T_best, dim=1).numpy()

    prepare.finalize(predict_fn)


if __name__ == "__main__":
    main()
