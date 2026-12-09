#!/usr/bin/env python3
"""train.py — R6: 3× roberta-base 种子集成（时间切片 95s×3，训完即卸载显存）。

R5 教训：成员常驻 GPU 导致 deberta-v3-base OOM——本版每成员训练完将最优
state_dict 移到 CPU 并释放显存（del + empty_cache），predict_fn 时逐个重载。
R4/R5 证据：roberta 单模 84s/145s 均达 ~0.067-0.069 平台；3 个独立种子等权
平均做纯方差削减。训练配方与 R4 成员完全一致（bf16+AdamW2e-5+LS0.05+余弦+最优检查点）。
"""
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

NAME = "roberta-base"
SEEDS = [1234, 2026, 777]
SLICE_S = 95.0
MAX_TOKENS = 320
LR, WD = 2e-5, 0.01
BATCH_SIZE = 32
LABEL_SMOOTH = 0.05
WARMUP_FRAC = 0.08


def pad_batch(seqs, pad_id):
    L = max(len(s) for s in seqs)
    out = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, :len(s)] = 1
    return out, mask


def main():
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    ids, labels, _, _ = prepare.load_all()
    tr, va, te = prepare.split()
    all_texts = prepare.texts()
    va_texts = [all_texts[i] for i in va]
    yva = torch.from_numpy(labels[va]).to(device)
    ytr_all = torch.from_numpy(labels[tr]).to(device)
    lossfn = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)
    sumfn = nn.CrossEntropyLoss(reduction="sum")

    tok = AutoTokenizer.from_pretrained(NAME)
    enc_tr = tok([all_texts[i] for i in tr], truncation=True,
                 max_length=MAX_TOKENS, padding=False)["input_ids"]
    enc_va = tok(va_texts, truncation=True, max_length=MAX_TOKENS,
                 padding=False)["input_ids"]

    t0 = time.time()
    T = prepare.TIME_BUDGET_SECONDS
    saved = []                                # (seed, cpu_state_dict)

    for seed in SEEDS:
        t_start = time.time()
        slice_T = min(SLICE_S, T - (t_start - t0) - 8.0)
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = AutoModelForSequenceClassification.from_pretrained(
            NAME, num_labels=len(prepare.CATEGORIES)).to(device)

        @torch.no_grad()
        def eval_va(m):
            m.eval()
            tot, correct, n_seen = 0.0, 0, 0
            for j in range(0, len(enc_va), 128):
                xb, mb = pad_batch(enc_va[j:j + 128], tok.pad_token_id)
                xb, mb = xb.to(device), mb.to(device)
                yb = yva[j:j + 128]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = m(input_ids=xb, attention_mask=mb).logits
                tot += float(sumfn(logits.float(), yb))
                correct += int((logits.argmax(1) == yb).sum())
                n_seen += len(xb)
            m.train()
            return tot / n_seen, correct / n_seen

        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
        epochs, steps = 0, 0
        best_val = float("inf")
        best_state = None
        n = len(enc_tr)
        while time.time() - t_start < slice_T and time.time() - t0 < T - 5.0:
            epochs += 1
            frac = (time.time() - t_start) / slice_T
            for g in opt.param_groups:
                warm = min(1.0, frac / WARMUP_FRAC)
                g["lr"] = LR * warm * 0.5 * (1 + np.cos(np.pi * min(1.0, frac)))
            perm = np.random.permutation(n)
            for b0 in range(0, n, BATCH_SIZE):
                if time.time() - t_start >= slice_T or time.time() - t0 >= T - 5.0:
                    break
                steps += 1
                sel = perm[b0:b0 + BATCH_SIZE]
                xb, mb = pad_batch([enc_tr[i] for i in sel], tok.pad_token_id)
                xb, mb = xb.to(device), mb.to(device)
                yb = ytr_all[torch.from_numpy(np.asarray(sel))]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(input_ids=xb, attention_mask=mb).logits
                loss = lossfn(logits.float(), yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            vl, va_acc = eval_va(model)
            if vl < best_val:
                best_val = vl
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            print(f"[seed {seed}] epoch {epochs}: val_loss={vl:.4f} "
                  f"val_acc={va_acc:.4f} ({time.time() - t0:.1f}s)", flush=True)
        saved.append((seed, best_state))
        print(f"[seed {seed}] done best={best_val:.4f} "
              f"slice={time.time() - t_start:.1f}s", flush=True)
        del model, opt, params
        torch.cuda.empty_cache()

    # ---------------- 集成预测 + 收尾契约（逐成员重载，防 OOM） ----------------
    @torch.no_grad()
    def predict_fn(texts):
        probs = []
        for seed, state in saved:
            torch.manual_seed(seed)
            model = AutoModelForSequenceClassification.from_pretrained(
                NAME, num_labels=len(prepare.CATEGORIES)).to(device)
            model.load_state_dict(state)
            model.eval()
            out = []
            for j in range(0, len(texts), 128):
                enc = tok(list(texts[j:j + 128]), truncation=True,
                          max_length=MAX_TOKENS, padding=True,
                          return_tensors="pt").to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(**enc).logits
                out.append(torch.softmax(logits.float(), dim=1).cpu())
            probs.append(torch.cat(out))
            del model
            torch.cuda.empty_cache()
        return (sum(probs) / len(probs)).numpy()

    import prepare as _p
    va_loss, va_acc = _p.finalize(predict_fn)
    print(json.dumps({"val_loss": round(va_loss, 6),
                      "val_acc": round(va_acc, 4),
                      "n_members": len(saved),
                      "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
