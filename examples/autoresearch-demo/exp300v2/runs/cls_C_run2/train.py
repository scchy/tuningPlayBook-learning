#!/usr/bin/env python3
"""train.py — 实验 5：集成 = TF-IDF+LogReg(C=128, 固定不CV) + DeBERTa 微调。
预算内先拟合 LogReg（~35s），DeBERTa 用剩余时间（留 finalize 缓冲）。
融合：算术/几何加权平均，权重小网格在 val 上选（val 即本任务选择指标）。"""
from __future__ import annotations

import json
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn

import prepare

MODEL = "microsoft/deberta-v3-base"
MAXLEN = 256            # 由 R3/R4 结果决定，跑前改
BATCH = 16
LR = 1e-5
WD = 0.01
WARMUP_FRAC = 0.05
EPOCHS_PLAN = 8
EVAL_PER_EPOCH = 2
FINALIZE_BUF = 25.0     # restore + finalize 的缓冲
LR_C = 128.0


def main():
    torch.manual_seed(prepare.SEED)
    np.random.seed(prepare.SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    from transformers import (AutoTokenizer,
                              AutoModelForSequenceClassification,
                              get_cosine_schedule_with_warmup)

    texts_all = prepare.texts()
    _, labels, _, _ = prepare.load_all()
    tr, va, te = prepare.split()
    tr_texts = [str(texts_all[i]) for i in tr]
    va_texts = [str(texts_all[i]) for i in va]
    ytr_np, yva_np = labels[tr], labels[va]

    t0 = time.time()

    # ---------- 成员 1：TF-IDF + LogReg（C 固定 128，R2 已选好） ----------
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion
    from sklearn.linear_model import LogisticRegression

    fe = FeatureUnion([
        ("w", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                              strip_accents="unicode", dtype=np.float32)),
        ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                              min_df=3, sublinear_tf=True, dtype=np.float32)),
    ])
    Xtr = fe.fit_transform(tr_texts)
    from sklearn.model_selection import StratifiedKFold
    cv3 = StratifiedKFold(3, shuffle=True, random_state=prepare.SEED)
    best_C, best_cv = LR_C, np.inf
    for C_ in [128.0, 256.0, 512.0]:
        probs = np.zeros((len(ytr_np), 4))
        for tr_i, ho_i in cv3.split(Xtr, ytr_np):
            m_ = LogisticRegression(C=C_, max_iter=3000, solver="saga")
            m_.fit(Xtr[tr_i], ytr_np[tr_i])
            probs[ho_i] = m_.predict_proba(Xtr[ho_i])
        ll = -np.mean(np.log(np.clip(probs[np.arange(len(ytr_np)), ytr_np],
                                      1e-12, 1.0)))
        print(f"  C={C_}: cv3_logloss={ll:.4f}", flush=True)
        if ll < best_cv:
            best_C, best_cv = C_, ll
    print(f"chosen C={best_C} ({time.time() - t0:.0f}s)", flush=True)
    clf = LogisticRegression(C=best_C, max_iter=3000, solver="saga", n_jobs=8)
    clf.fit(Xtr, ytr_np)
    # 成员2：多样化线性（binary word1-3 + char2-4，lbfgs C=64）
    from sklearn.preprocessing import normalize
    fe2 = FeatureUnion([
        ("w", TfidfVectorizer(ngram_range=(1, 3), min_df=2, binary=True,
                              sublinear_tf=False, strip_accents="unicode",
                              dtype=np.float32)),
        ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4),
                              min_df=3, sublinear_tf=True, dtype=np.float32)),
    ])
    Xtr2 = fe2.fit_transform(tr_texts)
    clf2 = LogisticRegression(C=64.0, max_iter=2000, solver="saga", n_jobs=8)
    clf2.fit(Xtr2, ytr_np)
    print(f"logreg done ({time.time() - t0:.0f}s)", flush=True)

    # ---------- 成员 2：DeBERTa 微调（剩余预算） ----------
    ytr = torch.from_numpy(ytr_np).to(device)
    tok = AutoTokenizer.from_pretrained(MODEL)
    t_enc = tok(tr_texts, truncation=True, max_length=MAXLEN)
    v_enc = tok(va_texts, truncation=True, max_length=MAXLEN)

    def collate(enc, idxs):
        batch = tok.pad([{"input_ids": enc["input_ids"][i]} for i in idxs])
        return (torch.tensor(batch["input_ids"]).to(device),
                torch.tensor(batch["attention_mask"]).to(device))

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=len(prepare.CATEGORIES)).to(device)
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if (p.ndim == 1 or "bias" in n) else decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": WD},
         {"params": no_decay, "weight_decay": 0.0}], lr=LR, betas=(0.9, 0.999))
    steps_per_epoch = (len(tr_texts) + BATCH - 1) // BATCH
    total_steps = steps_per_epoch * EPOCHS_PLAN
    sched = get_cosine_schedule_with_warmup(
        opt, int(total_steps * WARMUP_FRAC), total_steps)
    lossfn = nn.CrossEntropyLoss()
    lossfn_sum = nn.CrossEntropyLoss(reduction="sum")

    v_batches = [(collate(v_enc, list(range(i, min(i + 64, len(va_texts))))),
                  torch.from_numpy(yva_np[i:i + 64]).to(device))
                 for i in range(0, len(va_texts), 64)]

    @torch.no_grad()
    def val_probs():
        model.eval()
        out = []
        for (ids, mask), _ in v_batches:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=ids, attention_mask=mask).logits
            out.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        model.train()
        return np.concatenate(out, axis=0)

    deb_cap = prepare.TIME_BUDGET_SECONDS - (time.time() - t0) - FINALIZE_BUF
    deb_t0 = time.time()
    n_tr = len(tr_texts)
    order = np.arange(n_tr)
    best_loss, best_state, ep, step = float("inf"), None, 0, 0
    stop = False
    while not stop:
        ep += 1
        rng = np.random.RandomState(prepare.SEED + ep)
        rng.shuffle(order)
        eval_points = {int(steps_per_epoch * (k + 1) / EVAL_PER_EPOCH)
                       for k in range(EVAL_PER_EPOCH)}
        step_in_ep = 0
        for b0 in range(0, n_tr, BATCH):
            if time.time() - deb_t0 >= deb_cap:
                stop = True
                break
            idxs = order[b0:b0 + BATCH]
            ids, mask = collate(t_enc, idxs)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=ids, attention_mask=mask).logits
            loss = lossfn(out.float(), ytr[idxs])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            step_in_ep += 1
            if step_in_ep in eval_points:
                p = val_probs()
                vl = -np.mean(np.log(np.clip(
                    p[np.arange(len(yva_np)), yva_np], 1e-12, 1.0)))
                if vl < best_loss:
                    best_loss = vl
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in model.state_dict().items()}
                print(f"ep{ep} step{step}: deb_val_loss={vl:.4f} "
                      f"best={best_loss:.4f} ({time.time() - t0:.0f}s)",
                      flush=True)
                if time.time() - deb_t0 >= deb_cap - 25:
                    stop = True
                    break
        if ep >= EPOCHS_PLAN:
            stop = True
    if best_state is not None:
        model.load_state_dict(best_state)

    p_deb_val = val_probs()
    p_lr_val = clf.predict_proba(fe.transform(va_texts))
    p_l2_val = clf2.predict_proba(fe2.transform(va_texts))

    def ce(p):
        return float(-np.mean(np.log(np.clip(
            p[np.arange(len(yva_np)), yva_np], 1e-12, 1.0))))

    # 三成员几何融合权重网格（val=本任务选择指标）
    ld = np.log(np.clip(p_deb_val, 1e-12, 1))
    l1 = np.log(np.clip(p_lr_val, 1e-12, 1))
    l2 = np.log(np.clip(p_l2_val, 1e-12, 1))
    cands = []
    for wd in np.arange(0.0, 0.55, 0.05):
        for w1 in np.arange(0.0, 1.01 - wd, 0.05):
            w2 = 1.0 - wd - w1
            if w2 < -1e-9:
                continue
            cands.append(((round(wd, 2), round(w1, 2), round(max(w2, 0), 2)),
                          np.exp(wd * ld + w1 * l1 + max(w2, 0) * l2)))
    scored = [(w, ce(p / p.sum(1, keepdims=True)), p) for w, p in cands]
    (w_deb, w_l1, w_l2), best_fuse, best_p = min(scored, key=lambda x: x[1])
    print(f"fusion: geo w_deb={w_deb} w_l1={w_l1} w_l2={w_l2} "
          f"val_loss={best_fuse:.4f} (deb={ce(p_deb_val):.4f} "
          f"l1={ce(p_lr_val):.4f} l2={ce(p_l2_val):.4f})", flush=True)

    print(json.dumps({
        "val_loss": round(best_fuse, 6),
        "val_acc": round(float((best_p.argmax(1) == yva_np).mean()), 4),
        "epochs": ep, "steps": step, "C": best_C,
        "weights": [w_deb, w_l1, w_l2],
        "seconds": round(time.time() - t0, 1)}))

    @torch.no_grad()
    def deb_probs(new_texts, batch=64):
        model.eval()
        enc = tok(list(new_texts), truncation=True, max_length=MAXLEN)
        out = []
        for i in range(0, len(enc["input_ids"]), batch):
            b = tok.pad([{"input_ids": enc["input_ids"][j]}
                         for j in range(i, min(i + batch,
                                               len(enc["input_ids"])))])
            ids = torch.tensor(b["input_ids"]).to(device)
            mask = torch.tensor(b["attention_mask"]).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=ids, attention_mask=mask).logits
            out.append(torch.softmax(logits.double(), dim=1).cpu().numpy())
        return np.concatenate(out, axis=0)

    def predict_fn(new_texts):
        ld = np.log(np.clip(deb_probs(new_texts), 1e-12, 1.0))
        l1 = np.log(np.clip(clf.predict_proba(fe.transform(new_texts)),
                            1e-12, 1.0))
        l2 = np.log(np.clip(clf2.predict_proba(fe2.transform(new_texts)),
                            1e-12, 1.0))
        p = np.exp(w_deb * ld + w_l1 * l1 + w_l2 * l2)
        return p / p.sum(1, keepdims=True)

    prepare.finalize(predict_fn)   # 收尾契约：权威口径


if __name__ == "__main__":
    main()
