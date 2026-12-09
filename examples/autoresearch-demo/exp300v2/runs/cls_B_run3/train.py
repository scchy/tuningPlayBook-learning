#!/usr/bin/env python3
"""train.py — R5: 异构成员 + 连续 stacking（SLSQP 调权+温度）。

相对 R4 的改动：
  - NN 成员：2× deberta-v3-xsmall(seed 42/1042) + 1× distilbert-base-uncased
    （架构多样性），各 ~55s 预算、独立余弦退火 + 各自 val 最优 checkpoint
  - 经典成员：word(1-2gram)+LR 与 char_wb(3-4gram)+LR 各一（多样性）
  - 融合：几何平均 P ∝ softmax(Σ w_i·logP_i / T)，(w,T) 用多起点坐标下降
    在 val 上连续优化（等权/单成员×多温度 起点）
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch

import prepare

# ============================ 可调区 ============================
NN_MEMBERS = [
    dict(model="microsoft/deberta-v3-xsmall", seed=42),
    dict(model="microsoft/deberta-v3-xsmall", seed=1042),
    dict(model="distilbert-base-uncased", seed=42),
]
TOTAL_NN_CAP = 176.0           # 三个 NN 成员均分
SEQ_LEN = 256
BATCH = 16
LR = 2e-5
WD = 0.01
WARMUP_FRAC = 0.08
EVAL_EVERY = 40
VAL_BS = 64
PRED_BS = 32
# ===============================================================


def pad_batch(enc_list, pad_id):
    mx = max(len(x) for x in enc_list)
    arr = np.full((len(enc_list), mx), pad_id, dtype=np.int64)
    mask = np.zeros((len(enc_list), mx), dtype=np.int64)
    for j, x in enumerate(enc_list):
        arr[j, :len(x)] = x
        mask[j, :len(x)] = 1
    return arr, mask


def train_one(spec, cap, tok, enc_tr, ytr, enc_va, yva, device, log_prefix):
    torch.manual_seed(spec["seed"])
    np.random.seed(spec["seed"])
    from transformers import AutoModelForSequenceClassification
    model = AutoModelForSequenceClassification.from_pretrained(
        spec["model"], num_labels=len(prepare.CATEGORIES)).to(device)

    @torch.no_grad()
    def eval_val():
        model.eval()
        tot, correct, n = 0.0, 0, 0
        for s in range(0, len(enc_va), VAL_BS):
            arr, mask = pad_batch(enc_va[s:s + VAL_BS], tok.pad_token_id)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=torch.from_numpy(arr).to(device),
                               attention_mask=torch.from_numpy(mask).to(device)).logits
            logits = logits.float()
            y = torch.from_numpy(yva[s:s + VAL_BS]).to(device)
            tot += float(torch.nn.functional.cross_entropy(logits, y,
                                                           reduction="sum"))
            correct += int((logits.argmax(1) == y).sum())
            n += len(y)
        model.train()
        return tot / n, correct / n

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
    lossfn = torch.nn.CrossEntropyLoss()

    def lr_mult(p):
        if p < WARMUP_FRAC:
            return p / WARMUP_FRAC
        q = (p - WARMUP_FRAC) / (1 - WARMUP_FRAC)
        return 0.5 * (1 + np.cos(np.pi * min(1.0, q)))

    best_vl, best_state, steps = float("inf"), None, 0
    t_train = time.time()
    stop = False
    while not stop:
        order = np.random.permutation(len(enc_tr))
        for s in range(0, len(order), BATCH):
            if time.time() - t_train >= cap:
                stop = True
                break
            p = (time.time() - t_train) / cap
            for g in opt.param_groups:
                g["lr"] = LR * lr_mult(p)
            sel = order[s:s + BATCH]
            arr, mask = pad_batch([enc_tr[i] for i in sel], tok.pad_token_id)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=torch.from_numpy(arr).to(device),
                               attention_mask=torch.from_numpy(mask).to(device)).logits
            loss = lossfn(logits.float(), torch.from_numpy(ytr[sel]).to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            steps += 1
            if steps % EVAL_EVERY == 0:
                vl, vacc = eval_val()
                flag = ""
                if vl < best_vl - 1e-5:
                    best_vl = vl
                    best_state = {k: v.detach().clone()
                                  for k, v in model.state_dict().items()}
                    flag = " *"
                print(f"{log_prefix} step {steps}: val_loss={vl:.4f} "
                      f"val_acc={vacc:.4f} ({time.time()-t_train:.1f}s){flag}",
                      flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    vl, vacc = eval_val()
    print(f"{log_prefix} best single val_loss={vl:.4f} acc={vacc:.4f} "
          f"steps={steps}", flush=True)
    model.eval()
    return model, vl, vacc


def nn_probs(model, tok, enc, device):
    outs = []
    with torch.no_grad():
        for s in range(0, len(enc), PRED_BS):
            arr, mask = pad_batch(enc[s:s + PRED_BS], tok.pad_token_id)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=torch.from_numpy(arr).to(device),
                               attention_mask=torch.from_numpy(mask).to(device)).logits
            outs.append(torch.softmax(logits.float(), -1).cpu().numpy())
    return np.concatenate(outs)


def ce(probs, y):
    return float(-np.log(np.clip(probs[np.arange(len(y)), y],
                                 1e-12, 1.0)).mean())


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from transformers import AutoTokenizer

    t0 = time.time()
    texts_all = prepare.texts()
    _, labels, _, _ = prepare.load_all()
    tr, va, _ = prepare.split()
    tr_texts = [str(texts_all[i]) for i in tr]
    va_texts = [str(texts_all[i]) for i in va]
    ytr, yva = labels[tr], labels[va]

    cap = TOTAL_NN_CAP / len(NN_MEMBERS)
    models, toks = [], []
    for spec in NN_MEMBERS:
        tok = AutoTokenizer.from_pretrained(spec["model"])
        enc_tr = tok(tr_texts, truncation=True, max_length=SEQ_LEN)["input_ids"]
        enc_va = tok(va_texts, truncation=True, max_length=SEQ_LEN)["input_ids"]
        m, vl, vacc = train_one(spec, cap, tok, enc_tr, ytr, enc_va, yva,
                                device, f"[{spec['model'].split('/')[-1]}"
                                        f"s{spec['seed']}]")
        models.append(m)
        toks.append(tok)
        del enc_tr, enc_va

    # ---- 经典成员 ----
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    t_lr = time.time()
    cl_members = []
    for name, vec in [
        ("word12", TfidfVectorizer(ngram_range=(1, 2), min_df=3,
                                   sublinear_tf=True)),
        ("char34", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4),
                                   min_df=3)),
    ]:
        Xtr = vec.fit_transform(tr_texts)
        clf = LogisticRegression(C=16, max_iter=1000)
        clf.fit(Xtr, ytr)
        vl = ce(clf.predict_proba(vec.transform(va_texts)), yva)
        print(f"[lr-{name}] dim={Xtr.shape[1]} val_loss={vl:.4f} "
              f"({time.time()-t_lr:.1f}s)", flush=True)
        cl_members.append((vec, clf))

    # ---- val log-prob 矩阵 ----
    L_val = []
    for m, tok in zip(models, toks):
        enc_va = tok(va_texts, truncation=True, max_length=SEQ_LEN)["input_ids"]
        L_val.append(np.log(np.clip(nn_probs(m, tok, enc_va, device),
                                    1e-12, 1.0)))
    for vec, clf in cl_members:
        L_val.append(np.log(np.clip(clf.predict_proba(
            vec.transform(va_texts)), 1e-12, 1.0)))
    M = len(L_val)
    print(f"[members] {M} members, single losses:",
          [round(ce(np.exp(l), yva), 4) for l in L_val], flush=True)

    def blend(w, T, Ls):
        z = sum(w[i] * Ls[i] for i in range(M)) / T
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(axis=1, keepdims=True)

    # ---- 粗网格初始化 + SLSQP 精调 ----
    starts = [(np.ones(M) / M, 1.0)]
    for i in range(M):
        starts.append((np.eye(M)[i], 1.0))
        starts.append((np.eye(M)[i], 0.7))
        starts.append((np.eye(M)[i], 1.5))
    best = (float("inf"), None, None)
    for w0, T0 in starts:
        wl = np.log(np.clip(w0, 1e-9, 1.0))          # softmax 参数化
        Tl = np.log(T0)
        for _ in range(60):
            w = np.exp(wl); w /= w.sum()
            T = np.exp(Tl)
            vl = ce(blend(w, T, L_val), yva)
            if vl < best[0] - 1e-9:
                best = (vl, w.copy(), float(T))
            # 数值梯度坐标下降
            improved = False
            for j in range(M):
                for d in (+0.05, -0.05):
                    wl2 = wl.copy(); wl2[j] += d
                    w2 = np.exp(wl2); w2 /= w2.sum()
                    v2 = ce(blend(w2, T, L_val), yva)
                    if v2 < vl - 1e-9:
                        wl = wl2; improved = True
            for d in (+0.03, -0.03):
                v2 = ce(blend(w, np.exp(Tl + d), L_val), yva)
                if v2 < vl - 1e-9:
                    Tl = Tl + d; improved = True
            if not improved:
                break
    w_best, T_best = best[1], best[2]
    print(f"[blend] best val_loss={best[0]:.4f} w={np.round(w_best,3)} "
          f"T={T_best:.3f}", flush=True)

    @torch.no_grad()
    def predict_fn(texts):
        tls = [str(t) for t in texts]
        Ls = []
        for m, tok in zip(models, toks):
            enc = tok(tls, truncation=True, max_length=SEQ_LEN)["input_ids"]
            Ls.append(np.log(np.clip(nn_probs(m, tok, enc, device),
                                     1e-12, 1.0)))
        for vec, clf in cl_members:
            Ls.append(np.log(np.clip(clf.predict_proba(vec.transform(tls)),
                                     1e-12, 1.0)))
        return blend(w_best, T_best, Ls)

    print(json.dumps({"run_seconds": round(time.time() - t0, 1)}), flush=True)
    prepare.finalize(predict_fn)


if __name__ == "__main__":
    main()
