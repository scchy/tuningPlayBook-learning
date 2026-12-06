#!/usr/bin/env python3
"""train.py — agent 唯一可以修改的文件（模型 / 优化器 / 训练循环全在这里）。

仿 karpathy/autoresearch：本文件是实验对象本身。每次实验 = 对本文件的一次
修改 + 在固定墙钟预算（prepare.TIME_BUDGET_SECONDS，禁改）下运行一次。

约束（由 prepare.py 固定，不得绕过）：
  - 数据与划分来自 prepare.load_all() / prepare.split()
  - 指标 = 最终 val_loss（prepare.evaluate 的口径），唯一 keep/discard 依据
  - 预算耗尽即停，禁止超时训练

当前配置（E4）：E3 证据显示深过拟合成员拖垮集成（切片最低值 m03 后 U 型上升），
故重新分配成员预算：prime 截断（每成员 48 epochs ≈ 1.8×个体 prime）+ 顺序填满
预算的更多成员；前向仅对已训练成员求均值（AD-6）。EN-3/EN-6 口径不变。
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

import prepare

# ============================ 可调区：模型与优化（agent 修改这里） ============

HIDDEN = {"emb_dim": 64, "n_filters": 50, "kernel_sizes": (3, 4, 5),
          "dropout": 0.5}
OPTIM = {"optimizer": "adam", "lr": 1e-3, "momentum": 0.9, "beta1": 0.9,
         "weight_decay": 0.0, "warmup_steps": 0, "clip": 0.0}
BATCH_SIZE = 32
ENSEMBLE = {"n_members": 64, "member_epochs": 48, "eval_every": 8}


class Net(nn.Module):
    """TextCNN（Kim 2014）。"""

    def __init__(self, vocab_size):
        super().__init__()
        e, f, ks = HIDDEN["emb_dim"], HIDDEN["n_filters"], HIDDEN["kernel_sizes"]
        self.emb = nn.Embedding(vocab_size, e, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(e, f, k) for k in ks])
        self.drop = nn.Dropout(HIDDEN["dropout"])
        self.fc = nn.Linear(f * len(ks), len(prepare.CATEGORIES))

    def forward(self, ids):
        x = self.emb(ids).transpose(1, 2)
        feats = [torch.relu(c(x)).max(dim=2).values for c in self.convs]
        return self.fc(self.drop(torch.cat(feats, dim=1)))


class Ensemble(nn.Module):
    """独立成员集成；前向 = 已训练成员的 logits 均值（AD-6）。

    n_trained 之前的成员参与前向；之后的成员视为不存在（未初始化完成）。
    """

    def __init__(self, vocab_size):
        super().__init__()
        self.members = nn.ModuleList()
        for k in range(ENSEMBLE["n_members"]):
            torch.manual_seed(prepare.SEED + 1000 * (k + 1))   # 独立初始化
            self.members.append(Net(vocab_size))
        self.n_trained = 0

    def forward(self, ids):
        return torch.stack([m(ids) for m in self.members[:self.n_trained]]).mean(0)


def make_optimizer(params):
    if OPTIM["optimizer"] == "sgd":
        return torch.optim.SGD(params, lr=OPTIM["lr"],
                               momentum=OPTIM["momentum"],
                               weight_decay=OPTIM["weight_decay"])
    return torch.optim.Adam(params, lr=OPTIM["lr"],
                            betas=(OPTIM["beta1"], 0.999),
                            weight_decay=OPTIM["weight_decay"])

# ============================ 固定流程：预算内训练 + 评估 ====================


def main():
    torch.manual_seed(prepare.SEED)
    np.random.seed(prepare.SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ids, labels, _, vocab_size = prepare.load_all()
    tr, va, te = prepare.split()
    Xtr = torch.from_numpy(ids[tr]).to(device)
    ytr = torch.from_numpy(labels[tr]).to(device)

    model = Ensemble(vocab_size).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = make_optimizer(params)
    lossfn = nn.CrossEntropyLoss()

    budget = prepare.TIME_BUDGET_SECONDS
    K, me, ev = (ENSEMBLE["n_members"], ENSEMBLE["member_epochs"],
                 ENSEMBLE["eval_every"])
    t0 = time.time()
    epochs, steps = 0, 0
    val_loss = val_acc = float("nan")
    best_loss, best_epoch, best_state, best_n = float("inf"), 0, None, 0
    n = len(Xtr)
    k = 0
    while time.time() - t0 < budget and k < K:          # 墙钟预算
        model.n_trained = k + 1                         # 本成员纳入前向
        torch.manual_seed(prepare.SEED + 7919 * (k + 1))  # 成员独立 shuffle/dropout
        for e in range(me):                             # prime 截断
            if time.time() - t0 >= budget:
                break
            epochs += 1
            perm = torch.randperm(n, device=device)
            for b0 in range(0, n, BATCH_SIZE):
                if time.time() - t0 >= budget:
                    break
                steps += 1
                if OPTIM["warmup_steps"] > 0:
                    for g in opt.param_groups:
                        g["lr"] = OPTIM["lr"] * min(1.0, steps / OPTIM["warmup_steps"])
                sel = perm[b0:b0 + BATCH_SIZE]
                loss = lossfn(model.members[k](Xtr[sel]), ytr[sel])  # 只训当前成员
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if OPTIM["clip"] > 0:
                    torch.nn.utils.clip_grad_norm_(params, OPTIM["clip"])
                opt.step()
            if (e + 1) % ev == 0 or e + 1 == me:        # 稀疏评估（AD-4 取舍）
                val_loss, val_acc = prepare.evaluate(model, ids[va], labels[va],
                                                     device)
                if val_loss < best_loss:  # EN-3: 最佳集成检查点
                    best_loss, best_epoch, best_n = val_loss, epochs, model.n_trained
                    best_state = {a: b.detach().clone() for a, b in
                                  model.state_dict().items()
                                  if int(a.split(".")[1]) < model.n_trained}
                print(f"[m{k:02d} e{e + 1}] n={model.n_trained} "
                      f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
                      f"best={best_loss:.4f} ({time.time() - t0:.1f}s)", flush=True)
        k += 1

    end_loss, end_acc = val_loss, val_acc                 # 预算末值（EN-6）
    if best_state is not None:                            # 回到最佳检查点
        model.n_trained = best_n
        model.load_state_dict(best_state, strict=False)   # 未训练成员不入快照
        val_loss, val_acc = prepare.evaluate(model, ids[va], labels[va], device)
    print(json.dumps({
        "val_loss": round(val_loss, 6), "val_acc": round(val_acc, 4),
        "val_loss_end": round(end_loss, 6), "val_acc_end": round(end_acc, 4),
        "best_epoch": best_epoch, "members_trained": best_n,
        "members_started": k, "epochs": epochs, "steps": steps,
        "seconds": round(time.time() - t0, 1), "device": str(device)}))


if __name__ == "__main__":
    main()
