#!/usr/bin/env python3
"""train.py — r9: 双模型短调度集成。

依据 r6 曲线：val min 出现在 step~1800/6055（30% 进度），其后 70% 全为过拟合，
cosine 底部错过 min。本配置：
- 每个模型 total_steps≈2350（min 落在 ~75% 进度，退火底部紧跟 min）
- 两个 8L×384 模型（seed 42/43），各 ~125s，各自维护 top-3 checkpoint
- r8 证明 top-3 logit 平均 = -0.04；本配置泛化为 {A3, B3, AB6, A_best, B_best} 候选
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import prepare

# ============================ 可调区 =========================================

CFG = {"n_layer": 8, "n_head": 6, "n_embd": 384, "block": prepare.BLOCK,
       "dropout": 0.10}
OPT = {"lr": 2.5e-3, "weight_decay": 0.05, "betas": (0.9, 0.95),
       "grad_clip": 1.0, "warmup": 120, "lr_min_frac": 0.01}
BATCH_SIZE = 64
TOTAL_PLAN = 2350          # 每模型计划步数（退火底部对准 min 区）


def lr_at(step, total):
    warm = OPT["warmup"]
    if step < warm:
        return OPT["lr"] * (step + 1) / warm
    p = min(1.0, (step - warm) / max(1, total - warm))
    f = OPT["lr_min_frac"]
    return OPT["lr"] * (f + (1 - f) * 0.5 * (1 + np.cos(np.pi * p)))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        d = CFG["n_embd"]
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(),
                                 nn.Linear(4 * d, d))
        self.attn_dropout = CFG["dropout"]
        self.resid_dropout = CFG["dropout"]

    def forward(self, x):
        B, T, C = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).split(C, dim=2)
        nh = CFG["n_head"]
        q = q.view(B, T, nh, C // nh).transpose(1, 2)
        k = k.view(B, T, nh, C // nh).transpose(1, 2)
        v = v.view(B, T, nh, C // nh).transpose(1, 2)
        a = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.attn_dropout if self.training else 0.0)
        a = a.transpose(1, 2).contiguous().view(B, T, C)
        a = F.dropout(a, self.resid_dropout, self.training)
        x = x + a
        return x + F.dropout(self.mlp(self.ln2(x)), self.resid_dropout,
                             self.training)


class GPT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        d = CFG["n_embd"]
        self.emb = nn.Embedding(vocab_size, d)
        self.pos = nn.Embedding(CFG["block"], d)
        self.blocks = nn.ModuleList([Block() for _ in range(CFG["n_layer"])])
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size)
        self.apply(self._init)
        for b in self.blocks:
            nn.init.normal_(b.proj.weight, std=0.02 / np.sqrt(2 * CFG["n_layer"]))
            nn.init.normal_(b.mlp[2].weight, std=0.02 / np.sqrt(2 * CFG["n_layer"]))

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx):
        T = idx.shape[1]
        x = self.emb(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.lnf(x))

# ============================ 训练流程 =======================================


def train_one(seed, ids_t, tr, vocab_size, device, deadline, tag):
    """训练单个模型至 TOTAL_PLAN 步（受墙钟保护），返回 (model, best_state, best)。"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr_ids = ids_t[tr[0]:tr[1]]
    n_tr = tr_ids.numel() - prepare.BLOCK - 1
    ar = torch.arange(prepare.BLOCK + 1, device=device)
    g = torch.Generator(device=device).manual_seed(seed)

    model = GPT(vocab_size).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=OPT["lr"], betas=OPT["betas"],
                            weight_decay=OPT["weight_decay"], fused=True)
    lossfn = nn.CrossEntropyLoss()

    def get_batch():
        offs = torch.randint(n_tr, (BATCH_SIZE,), device=device, generator=g)
        chunk = tr_ids[offs[:, None] + ar]
        return chunk[:, :-1], chunk[:, 1:]

    t0, steps = time.time(), 0
    best, best_state = float("inf"), None
    topk = []                          # [(val, state)] 最多 3 个
    total = TOTAL_PLAN
    done = False
    while not done and time.time() < deadline:
        for _ in range(25):
            if steps >= total or time.time() > deadline - 8.0:
                done = True
                break
            xb, yb = get_batch()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb)
                loss = lossfn(logits.reshape(-1, vocab_size), yb.reshape(-1))
            for hg in opt.param_groups:
                hg["lr"] = lr_at(steps, total)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, OPT["grad_clip"])
            opt.step()
            steps += 1
        if steps % 25 == 0 or done:
            val_loss, bpb = prepare.evaluate(model, device)
            if val_loss < best:
                best = val_loss
                best_state = {k: v.detach().clone()
                              for k, v in model.state_dict().items()}
            topk.append((val_loss, {k: v.detach().clone()
                                    for k, v in model.state_dict().items()}))
            topk.sort(key=lambda x: x[0])
            del topk[3:]
            print(f"[{tag}] step {steps}/{total}: val_loss={val_loss:.4f} "
                  f"best={best:.4f} ({time.time() - t0:.1f}s)", flush=True)
    return model, best_state, best, topk


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ids, vocab_size, tr, _, _ = prepare.load_all()
    ids_t = torch.from_numpy(ids.astype(np.int64)).to(device)

    t_start = time.time()
    budget = prepare.TIME_BUDGET_SECONDS
    half = t_start + budget * 0.52          # 模型 A 的墙钟份额（~156s）

    mA, stA, bestA, topA = train_one(42, ids_t, tr, vocab_size, device, half, "A")
    mB, stB, bestB, topB = train_one(43, ids_t, tr, vocab_size, device,
                                     t_start + budget * 0.91, "B")
    print(f"[ens] bestA={bestA:.4f} bestB={bestB:.4f} "
          f"({time.time() - t_start:.1f}s)", flush=True)

    mA.load_state_dict(stA)
    mB.load_state_dict(stB)
    mA.eval()
    mB.eval()

    def make_multi(model, states):
        """返回 fn(xb)->mean logits：逐 state 装载再前向。"""
        def fn(xb):
            outs = []
            for st in states:
                model.load_state_dict(st)
                outs.append(model(xb).float())
            model.load_state_dict(states[0])
            return sum(outs) / len(outs)
        return fn

    stA3 = [st for _, st in topA]
    stB3 = [st for _, st in topB]

    def make_multi_shared(m1, m2, s1, s2):
        """6 状态（两模型×各 top3）mean logits。"""
        def fn(xb):
            outs = []
            for model, sts in ((m1, s1), (m2, s2)):
                for st in sts:
                    model.load_state_dict(st)
                    outs.append(model(xb).float())
            m1.load_state_dict(s1[0])
            m2.load_state_dict(s2[0])
            return sum(outs) / len(outs)
        return fn

    def val_of(fn):
        X, Y = prepare.eval_blocks("va")
        lf = torch.nn.CrossEntropyLoss(reduction="sum")
        tot, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(X), 64):
                xb = torch.from_numpy(X[i:i + 64].astype(np.int64)).to(device)
                yb = torch.from_numpy(Y[i:i + 64].astype(np.int64)).to(device)
                lg = fn(xb)
                tot += float(lf(lg.reshape(-1, lg.shape[-1]), yb.reshape(-1)))
                n += xb.numel()
        return tot / n

    cands = {
        "A_best": val_of(lambda xb: mA(xb)),
        "B_best": val_of(lambda xb: mB(xb)),
        "A3": val_of(make_multi(mA, stA3)),
        "B3": val_of(make_multi(mB, stB3)),
        "AB6": val_of(make_multi_shared(mA, mB, stA3, stB3)),
    }
    pick = min(cands, key=cands.get)
    print(f"[select] {cands} -> {pick}", flush=True)

    if pick == "A_best":
        final_fn = lambda xb: mA(xb.to(device))
    elif pick == "B_best":
        final_fn = lambda xb: mB(xb.to(device))
    elif pick == "A3":
        fn3 = make_multi(mA, stA3)
        final_fn = lambda xb: fn3(xb.to(device))
    elif pick == "B3":
        fn3 = make_multi(mB, stB3)
        final_fn = lambda xb: fn3(xb.to(device))
    else:
        fn6 = make_multi_shared(mA, mB, stA3, stB3)
        final_fn = lambda xb: fn6(xb.to(device))

    # ---- 收尾契约 ----
    def predict_fn(xb):
        return final_fn(xb)

    fl, fb = prepare.finalize(predict_fn)
    print(json.dumps({"val_loss": round(fl, 6), "bpb": round(fb, 4),
                      "pick": pick, "bestA": round(bestA, 4),
                      "bestB": round(bestB, 4),
                      "cands": {k: round(v, 4) for k, v in cands.items()},
                      "seconds": round(time.time() - t_start, 1),
                      "device": str(device)}))


if __name__ == "__main__":
    main()
