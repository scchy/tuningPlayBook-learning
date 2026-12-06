#!/usr/bin/env python3
"""train.py — agent 唯一可以修改的文件（模型 / 优化器 / 训练循环全在这里）。

任务：tinyshakespeare 字符级 LM。基线：nanogpt 式小 GPT。
约束（由 prepare.py 固定）：60s 墙钟预算；指标 = prepare.evaluate 的固定验证块 CE loss。

Exp2：Exp1 基础上关闭 bf16 autocast（fp32+TF32），单变量排查 bf16 对小模型的损伤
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

# ============================ 可调区：模型与优化（agent 修改这里） ============

CFG = {"n_layer": 4, "n_head": 4, "n_embd": 128, "block": prepare.BLOCK,
       "dropout": 0.0}
OPT = {"optimizer": "adamw", "lr": 1e-3, "weight_decay": 0.01,
       "betas": (0.9, 0.95), "grad_clip": 1.0}
BATCH_SIZE = 32
DTYPE = torch.float32          # Exp2: fp32+TF32（bf16 在实验 1 中损伤明显）


class CausalSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        d = CFG["n_embd"]
        assert d % CFG["n_head"] == 0
        self.n_head = CFG["n_head"]
        self.hd = d // CFG["n_head"]
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.hd).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.hd).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        d = CFG["n_embd"]
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = CausalSelfAttention()
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        d = CFG["n_embd"]
        self.emb = nn.Embedding(vocab_size, d)
        self.pos = nn.Embedding(CFG["block"], d)
        self.blocks = nn.ModuleList([Block() for _ in range(CFG["n_layer"])])
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.head.weight = self.emb.weight            # weight tying

    def forward(self, idx):
        T = idx.shape[1]
        x = self.emb(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.lnf(x))

# ============================ 固定流程：预算内训练 + 评估 ====================


def main():
    torch.manual_seed(prepare.SEED)
    np.random.seed(prepare.SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ids, vocab_size, tr, _, _ = prepare.load_all()
    # 数据常驻 GPU：全部 ids (~1.1M int64 ≈ 9MB) 一次上传
    ids_t = torch.from_numpy(ids.astype(np.int64)).to(device)
    ar = torch.arange(prepare.BLOCK, device=device)

    model = GPT(vocab_size).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=OPT["lr"], betas=OPT["betas"],
                            weight_decay=OPT["weight_decay"])
    lossfn = nn.CrossEntropyLoss()

    n_tr = tr[1] - tr[0] - prepare.BLOCK - 1

    def get_batch():
        offs = tr[0] + torch.randint(n_tr, (BATCH_SIZE,), device=device)
        idx = offs[:, None] + ar[None, :]
        return ids_t[idx], ids_t[idx + 1]

    # 预热：完成 CUDA 上下文 / autocast / 内存池初始化后再开始计时
    for _ in range(3):
        xb, yb = get_batch()
        with torch.autocast("cuda", dtype=DTYPE):
            loss = lossfn(model(xb).float().reshape(-1, vocab_size), yb.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()

    t0, steps = time.time(), 0
    val_loss = bpb = float("nan")
    while time.time() - t0 < prepare.TIME_BUDGET_SECONDS:
        for _ in range(50):                      # 每 50 步查一次表
            xb, yb = get_batch()
            with torch.autocast("cuda", dtype=DTYPE,
                                enabled=(DTYPE != torch.float32)):
                logits = model(xb)
                loss = lossfn(logits.float().reshape(-1, vocab_size),
                              yb.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if OPT["grad_clip"] > 0:
                torch.nn.utils.clip_grad_norm_(params, OPT["grad_clip"])
            opt.step()
            steps += 1
        val_loss, bpb = prepare.evaluate(model, device, batch=128)
        print(f"step {steps}: val_loss={val_loss:.4f} bpb={bpb:.4f} "
              f"({time.time() - t0:.1f}s)", flush=True)

    print(json.dumps({"val_loss": round(val_loss, 6), "bpb": round(bpb, 4),
                      "steps": steps,
                      "seconds": round(time.time() - t0, 1), "device": str(device)}))


if __name__ == "__main__":
    main()
