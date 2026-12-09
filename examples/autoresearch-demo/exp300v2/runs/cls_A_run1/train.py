#!/usr/bin/env python3
"""R4 (r5d): R2 + 权重 EMA（Polyak 平均）。

单一问题（P3）：R2 曲线有步进式尖峰（0.033↔0.12），按 curve_diagnosis
动作表 → Polyak/EMA 平均是否降低 val_loss？其余与 R2 完全一致（batch16/lr2e-5）。
实现：GPU 常驻 EMA 副本（decay=0.998，有效窗口≈500 步）；评估/best-ckpt/predict
均用 EMA 权重；原始权重 final 末值同报（EN-6 双数）。
"""
from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import json
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

import prepare

# ============================ 可调区（本轮实验变量） =========================

CFG = dict(
    members=[                                   # 时间均分给每个成员（AD-6 预留）
        dict(name="microsoft/deberta-v3-base", seed=prepare.SEED, w=1.0),
    ],
    max_len=256,
    batch=16,
    lr=2e-5,
    wd=0.01,
    warmup_frac=0.06,
    schedule="cosine",
    amp="bf16",
    eval_every=50,          # 固定步数间隔评估（EN-1）
    ema_decay=0.998,        # 权重 EMA（Polyak）
    train_seconds=278.0,    # 墙钟训练预算（<300s，留收尾余量）
)

# ============================================================================


def amp_ctx(device):
    """bf16 autocast（仅 CUDA；CPU 下空上下文，便于冒烟测试）。"""
    import contextlib
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def lr_at(progress: float, base_lr: float) -> float:
    """时间进度驱动的 warmup+cosine（墙钟预算下总步数未知，用时间进度代替）。"""
    w = CFG["warmup_frac"]
    if progress < w:
        return base_lr * (0.5 + 0.5 * progress / w) if w > 0 else base_lr
    p = (progress - w) / (1.0 - w)
    return base_lr * 0.5 * (1.0 + np.cos(np.pi * min(1.0, p)))


@torch.no_grad()
def eval_model(model, ids, mask, y, device, batch=128):
    """与 prepare.evaluate 同口径：val 划分 + mean CE + acc。"""
    model.eval()
    tot, correct, n = 0.0, 0, 0
    lossfn = torch.nn.CrossEntropyLoss(reduction="sum")
    for i in range(0, len(ids), batch):
        xb = ids[i:i + batch].to(device, non_blocking=True)
        mb = mask[i:i + batch].to(device, non_blocking=True)
        yb = y[i:i + batch].to(device, non_blocking=True)
        with amp_ctx(device):
            logits = model(input_ids=xb, attention_mask=mb).logits
        tot += float(lossfn(logits.float(), yb))
        correct += int((logits.argmax(1) == yb).sum())
        n += len(xb)
    model.train()
    return tot / n, correct / n


def train_member(spec, texts, labels, tr, va, device, seconds, log_prefix=""):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.manual_seed(spec.get("seed", prepare.SEED))
    tok = AutoTokenizer.from_pretrained(spec["name"])

    def encode(ts):
        e = tok(ts, truncation=True, max_length=CFG["max_len"],
                padding="max_length", return_tensors="np")
        return (torch.from_numpy(e["input_ids"]),
                torch.from_numpy(e["attention_mask"]))

    Xtr, Mtr = encode([texts[i] for i in tr])
    Xva, Mva = encode([texts[i] for i in va])
    ytr = torch.from_numpy(labels[tr])
    yva = torch.from_numpy(labels[va])

    model = AutoModelForSequenceClassification.from_pretrained(
        spec["name"], num_labels=len(prepare.CATEGORIES)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"],
                            weight_decay=CFG["wd"],
                            fused=(device.type == "cuda"))
    lossfn = torch.nn.CrossEntropyLoss()
    import copy
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    d = CFG["ema_decay"]

    t0 = time.time()
    n = len(Xtr)
    steps, best = 0, dict(val_loss=float("inf"), val_acc=float("nan"), state=None)
    final = dict(val_loss=float("nan"), val_acc=float("nan"))
    ema_loss = None
    while time.time() - t0 < seconds:
        progress = min(1.0, (time.time() - t0) / seconds)
        for g in opt.param_groups:
            g["lr"] = lr_at(progress, CFG["lr"])
        perm = torch.randperm(n)
        for b0 in range(0, n, CFG["batch"]):
            if time.time() - t0 >= seconds:
                break
            sel = perm[b0:b0 + CFG["batch"]]
            xb = Xtr[sel].to(device, non_blocking=True)
            mb = Mtr[sel].to(device, non_blocking=True)
            yb = ytr[sel].to(device, non_blocking=True)
            with amp_ctx(device):
                logits = model(input_ids=xb, attention_mask=mb).logits
                loss = lossfn(logits.float(), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(d).add_(pm.detach(), alpha=1.0 - d)
                for be, bm in zip(ema_model.buffers(), model.buffers()):
                    be.copy_(bm)
            steps += 1
            ema_loss = float(loss) if ema_loss is None else \
                0.98 * ema_loss + 0.02 * float(loss)
            if steps % CFG["eval_every"] == 0:
                vl, vc = eval_model(ema_model, Xva, Mva, yva, device)
                if vl < best["val_loss"]:
                    best.update(val_loss=vl, val_acc=vc,
                                state={k: v.detach().to("cpu", copy=True)
                                       for k, v in ema_model.state_dict().items()})
                print(f"{log_prefix}step {steps}: val_loss={vl:.4f} "
                      f"val_acc={vc:.4f} train_ema={ema_loss:.4f} "
                      f"lr={opt.param_groups[0]['lr']:.2e} "
                      f"({time.time() - t0:.0f}s)", flush=True)
    vl, vc = eval_model(model, Xva, Mva, yva, device)
    final.update(val_loss=vl, val_acc=vc)
    print(f"{log_prefix}DONE steps={steps} best={best['val_loss']:.4f} "
          f"final={final['val_loss']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    return dict(spec=spec, tok=tok, model=model, best=best, final=final,
                steps=steps)


def make_predict_fn(members, device):
    """收尾契约：纯文本→[N,4] 概率。集成 = 成员 softmax 概率加权平均。"""
    for m in members:                    # 回溯 best checkpoint（EN-3）
        if m["best"]["state"] is not None:
            m["model"].load_state_dict(m["best"]["state"])
            m["model"].to(device).eval()
    ws = [m["spec"].get("w", 1.0) for m in members]

    @torch.no_grad()
    def predict_fn(texts):
        out = np.zeros((len(texts), len(prepare.CATEGORIES)))
        for m, w in zip(members, ws):
            for i in range(0, len(texts), 128):
                e = m["tok"](texts[i:i + 128], truncation=True,
                             max_length=CFG["max_len"], padding="max_length",
                             return_tensors="np")
                xb = torch.from_numpy(e["input_ids"]).to(device)
                mb = torch.from_numpy(e["attention_mask"]).to(device)
                with amp_ctx(device):
                    logits = m["model"](input_ids=xb, attention_mask=mb).logits
                p = torch.softmax(logits.float(), dim=1).cpu().numpy()
                out[i:i + 128] += w * p
        return out / sum(ws)

    return predict_fn


def main():
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    texts = prepare.texts()
    _, labels, _, _ = prepare.load_all()
    tr, va, te = prepare.split()
    np.random.seed(prepare.SEED)

    per = CFG["train_seconds"] / len(CFG["members"])
    members = []
    for k, spec in enumerate(CFG["members"]):
        m = train_member(spec, texts, labels, tr, va, device, per,
                         log_prefix=f"[m{k}] ")
        members.append(m)

    # 汇报（EN-6 双数：best 与末值）
    for k, m in enumerate(members):
        print(json.dumps({
            "member": k, "model": m["spec"]["name"], "steps": m["steps"],
            "best_val_loss": round(m["best"]["val_loss"], 6),
            "best_val_acc": round(m["best"]["val_acc"], 4),
            "final_val_loss": round(m["final"]["val_loss"], 6),
            "final_val_acc": round(m["final"]["val_acc"], 4)}))

    predict_fn = make_predict_fn(members, device)
    prepare.finalize(predict_fn)


if __name__ == "__main__":
    main()
