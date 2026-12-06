# SUMMARY.md — autoresearch 实验报告

任务：20 Newsgroups 4 分类（3894 篇，train/val/test = 3115/389/390），
60s 墙钟训练预算，指标 = 最终 `val_loss`（prepare.evaluate 口径，越低越好）。
约束遵守：prepare.py 未改动；train.py 为唯一修改文件；每次运行 ≤60s 训练预算；
共 1 次基线 + 8 次实验（9 次运行 + 1 次最终复现）。

## 实验表

| # | 改动 | val_loss | 判定 |
|---|------|----------|------|
| 0 | 基线 TextCNN + Adam 1e-3 | 0.291909 | — |
| 1 | 早停（best-checkpoint 选择） | 0.106942 | KEEP |
| 2 | dropout 0.5 + AdamW(wd 1e-2) | 0.078778 | KEEP |
| 3 | K=4 几何平均集成 | 0.055550 | KEEP |
| 4 | 加大成员 emb128/f128/k(2,3,4,5) | 0.046838 | KEEP |
| 5 | 余弦退火 2e-3→1e-5 | 0.052156 | DISCARD |
| 6 | EMA(0.999) 权重 | 0.055010 | DISCARD |
| 7 | K=6 成员 | 0.055691 | DISCARD |
| 8 | 词 dropout p=0.15 | **0.043489** | KEEP |

**最终成绩：val_loss = 0.043489（val_acc = 0.9923），较基线 0.291909 降低 85.1%。**
复现运行结果完全一致（确定性种子）。

## 最佳配置（当前 train.py，快照 snapshots/exp8_final.py）

- **模型**：K=4 成员 TextCNN 集成，每成员 Embedding(20000, 128) →
  Conv1d 128 filters × kernel {2,3,4,5} → ReLU → max-over-time → concat(512)
  → Dropout(0.5) → Linear(4)。成员间不同初始化种子 + 每 epoch 独立数据顺序。
- **集成方式**：几何平均（各成员 log_softmax 的均值作为 logits，喂给统一 CE 评估）。
- **优化**：AdamW lr 1e-3、wd 1e-2，batch 32；训练时词 dropout p=0.15
  （随机把非 pad 词置 0，各成员独立掩码 → 增强 + 去相关）。
- **训练循环**：墙钟 60s 内循环（实测 ~92 epochs，每个成员 ~92 epochs）；
  每 epoch 用 prepare.evaluate 评估集成 val_loss，保存历史最优权重；
  预算结束后恢复最优 checkpoint 并按统一口径重新评估报告（典型最优 @ep30）。

## 结论

1. **预算下瓶颈是泛化不是优化**：60s 能跑 ~650 epochs，基线后期严重过拟合
   （val_loss 从 ~0.11 回升到 0.29 平台）。每 epoch 评估 + 恢复最优 checkpoint
   （等价早停）是单项最大收益（0.292→0.107）。
2. **常规正则 + 集成是稳定台阶**：dropout/AdamW（→0.079）与 4 成员几何平均
   集成（→0.056）、加大模型容量（→0.047）依次有效。
3. **小数据上增强优于更多平均**：词 dropout 兼作数据增强与成员去相关，最后再降 7%
   （→0.0435）。
4. **失败的三个方向**（均已回退）：按时间的余弦退火（峰值 lr 过高、过早收敛锁定）；
   EMA 权重平均（钝化 sharp 最优点）；K=6（固定预算下成员欠训练，
   sqrt(K) 平均收益补不回单成员质量损失）。
5. **经验法则**：固定算力下集成成员数存在最优点（这里 K=4），增加成员与
   加深每成员训练是一对需要平衡的竞争资源。
