#!/usr/bin/env python3
"""R5: 集成 v2 —— DeBERTa(label smoothing 0.05) + 三路线性
(word C=256 / char35 C=128 / char35 C=512)，val 上小网格调 (w_deb, w_split, T2)。
"""
from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import prepare
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

MODEL = "microsoft/deberta-v3-base"
MAX_LEN = 256
BATCH = 16
LR = 2e-5
WD = 0.01
WARMUP_FRAC = 0.06
EVAL_BS = 64
PLAN_EPOCHS = 7
TRAIN_UNTIL = 215.0
LABEL_SMOOTH = 0.05


def soften(p, T):
    z = np.log(np.clip(p, 1e-12, 1)) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def main():
    torch.manual_seed(prepare.SEED)
    np.random.seed(prepare.SEED)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    texts = prepare.texts()
    _, labels, _, _ = prepare.load_all()
    tr, va, te = prepare.split()
    y_all = torch.tensor(labels)
    ytr = y_all[tr].to(device)
    yva = labels[va]
    tr_texts = [texts[i] for i in tr]
    va_texts = [texts[i] for i in va]

    # ---------------- 阶段 1：DeBERTa（label smoothing） ----------------
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    ex_tr = tok(tr_texts, truncation=True, max_length=MAX_LEN)
    ex_va = tok(va_texts, truncation=True, max_length=MAX_LEN)
    ex_tr = [{"input_ids": a, "attention_mask": b} for a, b in
             zip(ex_tr["input_ids"], ex_tr["attention_mask"])]
    ex_va = [{"input_ids": a, "attention_mask": b} for a, b in
             zip(ex_va["input_ids"], ex_va["attention_mask"])]

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=len(prepare.CATEGORIES), local_files_only=True
    ).to(device)

    n = len(ex_tr)
    total_steps = PLAN_EPOCHS * ((n + BATCH - 1) // BATCH)
    warm = max(10, int(WARMUP_FRAC * total_steps))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warm if s < warm
        else max(0.0, 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, total_steps - warm)))))
    lossfn = torch.nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)

    def batch_iter():
        order = torch.randperm(n)
        for b0 in range(0, n, BATCH):
            sel = order[b0:b0 + BATCH].tolist()
            bb = tok.pad([ex_tr[i] for i in sel], padding=True,
                         return_tensors="pt")
            yield ({k: v.to(device, non_blocking=True) for k, v in bb.items()},
                   ytr[sel])

    @torch.no_grad()
    def probs_deberta(exs, eval_bs=EVAL_BS):
        model.eval()
        out = []
        for b0 in range(0, len(exs), eval_bs):
            bb = tok.pad(exs[b0:b0 + eval_bs], padding=True,
                         return_tensors="pt")
            bb = {k: v.to(device) for k, v in bb.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**bb).logits
            out.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        model.train()
        return np.concatenate(out)

    def val_ce(p):
        return float(-np.log(np.clip(p[np.arange(len(yva)), yva],
                                     1e-12, 1.0)).mean())

    t0 = time.time()
    best_ce, best_state, epoch = float("inf"), None, 0
    while time.time() - t0 < TRAIN_UNTIL:
        epoch += 1
        for bb, yb in batch_iter():
            if time.time() - t0 >= TRAIN_UNTIL:
                break
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**bb).logits
            loss = lossfn(logits.float(), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        pv = probs_deberta(ex_va)
        ce = val_ce(pv)
        flag = ""
        if ce < best_ce:
            best_ce, flag = ce, " *"
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        print(f"[deb] epoch {epoch}: val_ce={ce:.4f} "
              f"({time.time() - t0:.1f}s){flag}", flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"[deb] best val_ce={best_ce:.4f}", flush=True)

    # ---------------- 阶段 2：三路线性 ----------------
    word_v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    char_v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                             sublinear_tf=True, min_df=3, max_features=400000)
    Xw = word_v.fit_transform(tr_texts)
    Xc = char_v.fit_transform(tr_texts)
    lr_w = LogisticRegression(C=256.0, max_iter=2000).fit(Xw, labels[tr])
    lr_c128 = LogisticRegression(C=128.0, max_iter=2000).fit(Xc, labels[tr])
    lr_c512 = LogisticRegression(C=512.0, max_iter=2000).fit(Xc, labels[tr])
    print(f"[lin] fitted ({time.time() - t0:.1f}s)", flush=True)

    pv_deb = probs_deberta(ex_va)
    pw = soften(lr_w.predict_proba(word_v.transform(va_texts)), 0.6)
    pc128 = soften(lr_c128.predict_proba(char_v.transform(va_texts)), 0.6)
    pc512 = soften(lr_c512.predict_proba(char_v.transform(va_texts)), 0.6)

    # ---------------- 阶段 3：val 上调 (w_deb, split, T2) ----------------
    best = (0.0, None, 1.0, float("inf"))
    for w in (0.0, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5):
        for split in ((0.2, 0.8, 0.0), (0.15, 0.6, 0.25), (0.2, 0.6, 0.2),
                      (0.1, 0.7, 0.2)):
            p_lin = (split[0] * pw + split[1] * pc128 + split[2] * pc512)
            for T2 in (0.6, 0.7, 0.85, 1.0, 1.15):
                ce = val_ce(soften(w * pv_deb + (1 - w) * p_lin, T2))
                if ce < best[3]:
                    best = (w, split, T2, ce)
    W_DEB, SPLIT, T2, ce = best
    print(f"[blend] w_deb={W_DEB} split={SPLIT} T2={T2} val_ce={ce:.4f} "
          f"(deb={best_ce:.4f})", flush=True)

    # ---------------- 收尾接口 ----------------
    def predict_fn(texts_in):
        enc = tok(list(texts_in), truncation=True, max_length=MAX_LEN)
        exs = [{"input_ids": a, "attention_mask": b} for a, b in
               zip(enc["input_ids"], enc["attention_mask"])]
        p_deb = probs_deberta(exs)
        Xwi = word_v.transform(texts_in)
        Xci = char_v.transform(texts_in)
        p_lin = (SPLIT[0] * soften(lr_w.predict_proba(Xwi), 0.6)
                 + SPLIT[1] * soften(lr_c128.predict_proba(Xci), 0.6)
                 + SPLIT[2] * soften(lr_c512.predict_proba(Xci), 0.6))
        return soften(W_DEB * p_deb + (1 - W_DEB) * p_lin, T2)

    prepare.finalize(predict_fn)


if __name__ == "__main__":
    main()
