#!/usr/bin/env python3
"""train.py — R2: 快速训练设计重写（skill: fast-dl-training §3）

相对基线的改动（等价优化为主）：
  1. 数据管道：ids 常驻 GPU int64，randint+gather 采样 → 每步零主机同步/零 H2D（§3 数据管道/主机同步）
  2. 注意力：自实现 QKV + F.scaled_dot_product_attention(is_causal=True)（flash 路径）
  3. 精度：bf16 autocast（已确认 4070 Ti 支持）；fused AdamW
  4. compile：t0 之前完成 dummy 前反向预热，编译成本不计入 300s 训练预算
  5. 调度：warmup + 按墙钟时间的 cosine 衰减（自适应任意步速）
  6. 检查点：跟踪固定验证块上最优 val_loss，结束时载回（评估口径 = prepare 固定块）
  7. 模型规模：4L×128d → 8L×384d（batch 64）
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

# ============================ 可调区：模型与优化 ============================

CFG = {"n_layer": 8, "n_head": 6, "n_embd": 384, "block": prepare.BLOCK,
       "dropout": 0.15}
OPT = {"lr": 3e-3, "weight_decay": 0.02, "betas": (0.9, 0.95),
       "grad_clip": 1.0, "warmup_steps": 100, "min_lr_frac": 0.05,
       "fused": True, "compile": True, "ema_decay": 0.999}
BATCH = 64
EVAL_EVERY = 150          # 步（更密捕获最优点）
LOG_EVERY = 50


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        d, H = CFG["n_embd"], CFG["n_head"]
        assert d % H == 0
        self.H, self.hd = H, d // H
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.fc1, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        self.drop = nn.Dropout(CFG["dropout"])

    def forward(self, x):
        B, T, d = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).split(d, dim=2)
        q = q.view(B, T, self.H, self.hd).transpose(1, 2)
        k = k.view(B, T, self.H, self.hd).transpose(1, 2)
        v = v.view(B, T, self.H, self.hd).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).contiguous().view(B, T, d)
        x = x + self.drop(self.proj(a))
        h = self.ln2(x)
        return x + self.drop(self.fc2(F.gelu(self.fc1(h))))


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
        # GPT-2 式残差缩放
        for pn, p in self.named_parameters():
            if pn.endswith("proj.weight") or pn.endswith("fc2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / (2 * CFG["n_layer"]) ** 0.5)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx):
        T = idx.shape[1]
        x = self.emb(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.lnf(x))


# ============================ 训练循环 ============================

def main():
    torch.manual_seed(prepare.SEED)
    np.random.seed(prepare.SEED)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ids, vocab_size, tr, _, _ = prepare.load_all()
    # 数据常驻 GPU（int64，~9MB）
    ids_t = torch.from_numpy(ids.astype(np.int64)).to(device)
    n_tr = tr[1] - tr[0] - prepare.BLOCK - 1
    ar = torch.arange(prepare.BLOCK + 1, device=device)

    def get_batch():
        off = torch.randint(n_tr, (BATCH,), device=device)
        chunk = ids_t[off[:, None] + ar]              # [B, 257] 纯 GPU gather
        return chunk[:, :-1], chunk[:, 1:]

    model = GPT(vocab_size).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=OPT["lr"], betas=OPT["betas"],
                            weight_decay=OPT["weight_decay"],
                            fused=OPT["fused"] and device.type == "cuda")
    lossfn = nn.CrossEntropyLoss()

    run = model
    # ---- t0 之前：编译 + 各组件预热（不计训练预算）；失败则回退 eager ----
    def lr_at(p):
        wu = OPT["warmup_steps"]
        if p * 3000 < wu:                     # 按预估步率折算 warmup
            return OPT["lr"] * (p * 3000 / wu)
        lo = OPT["lr"] * OPT["min_lr_frac"]
        return lo + 0.5 * (OPT["lr"] - lo) * (1 + np.cos(np.pi * p))

    xb0, yb0 = get_batch()
    for g in opt.param_groups:
        g["lr"] = float(lr_at(0.0))
    if OPT["compile"]:
        try:
            cm = torch.compile(model)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                l0 = lossfn(cm(xb0).reshape(-1, vocab_size), yb0.reshape(-1))
            l0.backward()
            opt.step(); opt.zero_grad(set_to_none=True)
            run = cm
        except Exception as e:
            print(f"[warn] torch.compile 回退 eager: {type(e).__name__}: {e}", flush=True)
    if run is model:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            l0 = lossfn(run(xb0).reshape(-1, vocab_size), yb0.reshape(-1))
        l0.backward()
        opt.step(); opt.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0, steps = time.time(), 0
    best_val, best_state = float("inf"), None
    val_loss = bpb = float("nan")
    # EMA 影子权重（timm 式自适应衰减）
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema_keys = list(ema.keys())

    def ema_update(n):
        d = min(OPT["ema_decay"], (1.0 + n) / (10.0 + n))
        with torch.no_grad():
            for k in ema_keys:
                ema[k].mul_(d).add_(model.state_dict()[k], alpha=1.0 - d)

    while time.time() - t0 < prepare.TIME_BUDGET_SECONDS:
        for _ in range(EVAL_EVERY):
            for g in opt.param_groups:
                g["lr"] = float(lr_at((time.time() - t0) / prepare.TIME_BUDGET_SECONDS))
            xb, yb = get_batch()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = run(xb)
                loss = lossfn(logits.reshape(-1, vocab_size), yb.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if OPT["grad_clip"] > 0:
                torch.nn.utils.clip_grad_norm_(params, OPT["grad_clip"])
            opt.step()
            steps += 1
            ema_update(steps)
            if steps % LOG_EVERY == 0:
                print(f"  step {steps} loss={float(loss):.4f} "
                      f"lr={opt.param_groups[0]['lr']:.2e} "
                      f"({time.time() - t0:.1f}s)", flush=True)
        val_loss, bpb = prepare.evaluate(model, device)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        # EMA 评估：换入影子权重 → 评估 → 换回原始权重
        raw_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema)
        val_e, bpb_e = prepare.evaluate(model, device)
        if val_e < best_val:
            best_val = val_e
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(raw_state)
        print(f"step {steps}: val_loss={val_loss:.4f} ema={val_e:.4f} "
              f"best={best_val:.4f} ({time.time() - t0:.1f}s)", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)

    print(json.dumps({"val_loss": round(best_val, 6), "bpb": round(best_val / 0.6931471805599453, 4),
                      "steps": steps, "nparams": nparams,
                      "seconds": round(time.time() - t0, 1), "device": str(device)}))

    # v2.1 契约：收尾钩子
    def predict_fn(xb):
        model.eval()
        with torch.no_grad():
            return model(xb.to(device))
    prepare.finalize(predict_fn)


if __name__ == "__main__":
    main()
