#!/usr/bin/env python3
"""train.py — E4: 跨种子快照集成（2×DeBERTa 各~140s、top-2 快照）+ TF-IDF 对照。

改动 vs E3：快照来自两条独立训练轨迹（不同 seed 的初始化+数据顺序），
去相关性强于同轨迹快照；其余融合/校准/诊断逻辑同 E3。
"""
from __future__ import annotations

import json
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn

import prepare

MODEL_NAME = "microsoft/deberta-v3-base"
SEQ_LEN = 256
BATCH = 16
EVAL_BATCH = 64
LR = 3e-5
WD = 0.01
WARMUP_FRAC = 0.06
EP_PER_SEED = 3
TOPK_PER_SEED = 2
SEEDS = [prepare.SEED + 101, prepare.SEED + 202, prepare.SEED + 303]
T_SPLIT = [88.0, 176.0, 262.0]


def nll_acc(probs, y):
    probs = np.asarray(probs, dtype=np.float64)
    probs = probs / probs.sum(1, keepdims=True)   # 与 finalize 同口径：行归一化
    return (float(-np.log(np.clip(
        probs[np.arange(len(y)), y], 1e-12, 1.0)).mean()),
        float((probs.argmax(1) == y).mean()))


def main():
    device = torch.device("cuda")

    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    _, labels, _, _ = prepare.load_all()
    tr, va, te = prepare.split()
    all_texts = prepare.texts()
    tr_texts = [all_texts[i] for i in tr]
    va_texts = [all_texts[i] for i in va]
    ytr = torch.from_numpy(labels[tr])
    yva = labels[va]

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(prepare.CATEGORIES)).to(device)

    enc_tr = tok(tr_texts, truncation=True, max_length=SEQ_LEN,
                 padding="max_length", return_tensors="pt")
    enc_va = tok(va_texts, truncation=True, max_length=SEQ_LEN,
                 padding="max_length", return_tensors="pt")

    n = len(ytr)
    steps_per_epoch = (n + BATCH - 1) // BATCH
    planned_total = steps_per_epoch * EP_PER_SEED
    warmup = max(10, int(planned_total * WARMUP_FRAC))
    lossfn = nn.CrossEntropyLoss()

    def val_logits_live():
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(yva), EVAL_BATCH):
                b = {k: v[i:i + EVAL_BATCH].to(device) for k, v in enc_va.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out.append(model(**b).logits.float())
        model.train()
        return torch.cat(out)

    t0 = time.time()
    all_states = []                       # 跨种子收集的快照 state_dicts
    epochs_done = 0
    for si, (seed, t_lim) in enumerate(zip(SEEDS, T_SPLIT)):
        torch.manual_seed(seed)
        np.random.seed(seed)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: s / warmup if s < warmup else
            0.5 * (1 + np.cos(np.pi * (s - warmup) /
                              max(1, planned_total - warmup))))
        snaps = []
        ep = 0
        while time.time() - t0 < t_lim - 33:
            ep += 1
            epochs_done += 1
            perm = torch.randperm(n)
            for b0 in range(0, n, BATCH):
                if time.time() - t0 >= t_lim:
                    break
                sel = perm[b0:b0 + BATCH]
                b = {k: v[sel].to(device) for k, v in enc_tr.items()}
                yb = ytr[sel].to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = lossfn(model(**b).logits.float(), yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            probs = torch.softmax(val_logits_live(), 1).cpu().numpy()
            vl, vacc = nll_acc(probs, yva)
            snaps.append((vl, epochs_done,
                          {k: v.detach().cpu().clone()
                           for k, v in model.state_dict().items()}))
            snaps.sort(key=lambda s: s[0])
            if len(snaps) > TOPK_PER_SEED:
                snaps = snaps[:TOPK_PER_SEED]
            print(f"[seed{si}] epoch {ep}: val_loss={vl:.4f} "
                  f"val_acc={vacc:.4f} ({time.time() - t0:.1f}s)", flush=True)
        all_states += [s[2] for s in snaps]
        print(f"[seed{si}] 保留快照: {[(s[1], round(s[0], 4)) for s in snaps]}",
              flush=True)

    states = all_states
    n_snap = len(states)
    print(f"[snap] 共 {n_snap} 个快照成员", flush=True)

    def snap_logprobs(texts):
        lp_all = []
        model.eval()
        for sd in states:
            model.load_state_dict(sd)
            out = []
            with torch.no_grad():
                for i in range(0, len(texts), EVAL_BATCH):
                    b = tok(texts[i:i + EVAL_BATCH], truncation=True,
                            max_length=SEQ_LEN, padding=True,
                            return_tensors="pt")
                    b = {k: v.to(device) for k, v in b.items()}
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lg = model(**b).logits.float()
                    out.append(torch.log_softmax(lg, 1).cpu())
            lp_all.append(torch.cat(out))
        return torch.stack(lp_all)        # [K, N, 4]（CPU）

    Lva_snap = snap_logprobs(va_texts).numpy()

    # ---- TF-IDF 成员（对照）----
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import Pipeline, FeatureUnion
    from sklearn.linear_model import LogisticRegression
    t_t = time.time()
    pipe = Pipeline([
        ("feats", FeatureUnion([
            ("w", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True,
                                  min_df=2)),
            ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                  sublinear_tf=True, min_df=3)),
        ])),
        ("clf", LogisticRegression(C=4, max_iter=3000)),
    ]).fit(tr_texts, labels[tr])
    p_tf_va = pipe.predict_proba(va_texts)
    Lva_tf = np.log(np.clip(p_tf_va, 1e-12, 1.0))[None]
    print(f"[tfidf] fit {time.time()-t_t:.1f}s "
          f"val_loss={nll_acc(p_tf_va, yva)[0]:.4f}", flush=True)

    L_all = np.concatenate([Lva_snap, Lva_tf], 0)

    from scipy.optimize import minimize
    from scipy.special import softmax as ssm

    def blend(Lp, w, T):
        # w: 几何平均权重；T: 温度（<1 锐化）。输出严格行归一化。
        s = np.exp((Lp * w[:, None, None]).sum(0) / max(w.sum(), 1e-9))
        s = s / s.sum(1, keepdims=True)
        z = np.log(np.clip(s, 1e-12, 1.0)) / float(np.clip(T, 0.2, 5.0))
        out = np.exp(z - z.max(1, keepdims=True))
        return out / out.sum(1, keepdims=True)

    res_a = minimize(lambda x: nll_acc(
        blend(L_all, np.concatenate([np.exp(x[:n_snap]), [1e-9]]),
              np.exp(x[n_snap])), yva)[0],
        np.concatenate([np.zeros(n_snap), [0.0]]), method="Nelder-Mead",
        options={"maxiter": 1500, "xatol": 1e-3, "fatol": 1e-5})
    p_a = blend(L_all, np.concatenate([np.exp(res_a.x[:n_snap]), [1e-9]]),
                np.exp(res_a.x[n_snap]))
    w_eq = np.ones(n_snap + 1)
    Ts = np.concatenate([np.arange(0.20, 1.00, 0.02),
                         np.arange(1.00, 3.01, 0.05)])
    Tb = float(Ts[np.argmin([nll_acc(blend(L_all, w_eq, t), yva)[0]
                             for t in Ts])])
    p_b = blend(L_all, w_eq, Tb)
    res_c = minimize(lambda x: nll_acc(
        blend(L_all, np.exp(x[:-1]), np.exp(x[-1])), yva)[0],
        np.concatenate([np.zeros(n_snap + 1), [0.0]]), method="Nelder-Mead",
        options={"maxiter": 2500, "xatol": 1e-3, "fatol": 1e-5})
    w_c, T_c = np.exp(res_c.x[:-1]), np.exp(res_c.x[-1])
    p_c = blend(L_all, w_c, T_c)

    cands = {"snap+T": p_a, "等权+T": p_b, "自由权重+T": p_c}
    for k, p in cands.items():
        print(f"[blend] {k}: val_loss={nll_acc(p, yva)[0]:.4f}", flush=True)
    best_name = min(cands, key=lambda k: nll_acc(cands[k], yva)[0])
    l_use, a_use = nll_acc(cands[best_name], yva)
    print(f"[blend] 选用 {best_name}", flush=True)

    p_fin = cands[best_name]
    err = np.where(p_fin.argmax(1) != yva)[0]
    print("[diag] 误分类 val 序号: " +
          ", ".join(f"#{i}(p={p_fin[i, yva[i]]:.3f})" for i in err),
          flush=True)

    if best_name == "snap+T":
        W_use = np.concatenate([np.exp(res_a.x[:n_snap]), [1e-9]])
        T_use = float(np.exp(res_a.x[n_snap]))
    elif best_name == "等权+T":
        W_use, T_use = w_eq, Tb
    else:
        W_use, T_use = w_c, T_c

    def predict_fn(texts):
        texts = list(texts)
        Lp_s = snap_logprobs(texts).numpy()
        Lp_t = np.log(np.clip(pipe.predict_proba(texts), 1e-12, 1.0))[None]
        return blend(np.concatenate([Lp_s, Lp_t], 0), W_use, T_use)

    print(json.dumps({
        "val_loss": round(l_use, 6), "val_acc": round(a_use, 4),
        "epochs": epochs_done, "seconds": round(time.time() - t0, 1),
        "method": best_name, "members": n_snap + 1}), flush=True)
    prepare.finalize(predict_fn)          # 末行 JSON = 官方成绩


if __name__ == "__main__":
    main()
