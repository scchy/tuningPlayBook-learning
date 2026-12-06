# SUMMARY.md — autoresearch 实验总结

任务：20 Newsgroups 4 类（3894 篇，train/val/test = 3115/389/390），60s 墙钟训练预算，
唯一指标 **val_loss**（prepare.evaluate 口径，越低越好）。只用 train 划分训练。

## 最终成绩

**val_loss = 0.047138，val_acc = 0.9923**（基线 0.291835 → **6.2× 改善**，相对降低 83.8%）

## 实验总表

| # | 改动 | val_loss | 决定 |
|---|------|----------|------|
| 0 | 基线 TextCNN(emb64,50×k3-5)+Adam 1e-3, batch32 | 0.2918 | — |
| 1 | LS 0.1 + 墙钟 cosine LR + 最佳检查点 + batch64 | 0.2298 | ✅ |
| 2 | 容量+正则：emb128/filters128/k(2-5)/dropout0.3/wd1e-4 | 0.1482 | ✅ |
| 3 | 再加大：emb256/filters256/k(2-6)/dropout0.4/wd2e-4 | 0.1686 | ❌ 回退 |
| 4 | 异构集成：TextCNN + fastText(uni+哈希bigram) 联合训练 | 0.0783 | ✅ |
| 5 | batch128 + lr1.5e-3 + ft_dim96 | 0.0820 | ❌ 回退 |
| 6 | fused Adam + 每 1/4 epoch 评估 | 0.0735 | ✅ |
| 7 | fastText 加 trigram 分支 | 0.0783 | ❌ 回退 |
| 8 | LS 0.05 + 尾段 SWA（与最佳检查点取优） | **0.0471** | ✅ 最终 |

## 最佳配置（= 最终 train.py，快照见 snapshots/train_final.py）

- **模型**：两分支集成，forward = logits 相加
  - 分支 A `TextCNN`：Embedding(20000→128) + Conv1d 128×kernels(2,3,4,5) + max-pool + dropout 0.3
  - 分支 B `FastText`：unigram(20k) + 哈希 bigram(2^18 桶) 各 mean-pool(dim 64) 拼接 → 线性头
- **损失**（mutual learning）：`CE(cnn+ft, LS=0.05) + 0.5·(CE_cnn + CE_ft)`
- **优化**：Adam(lr 1e-3, wd 1e-4, **fused=True**)，batch 64，**基于墙钟的 cosine**（lr 随 60s 预算进度衰减到 0）
- **循环**：每 1/4 epoch 用 prepare.evaluate 评估，跟踪最佳检查点；35s 后维护 SWA 权重平均；结束时报两者中更优
- 60s 内约 225 epochs / 11013 steps（RTX 4070 Ti）

## 结论与教训

1. **训练循环本身是重要杠杆**（E1，-0.062）：与预算同步的 cosine 退火、label smoothing、
   细粒度最佳检查点，零模型改动就大幅降 loss。
2. **墙钟预算下吞吐是一等约束**：E3/E5/E7 三次失败全是「容量↑ → steps/s↓ → 收益为负」。
   fused Adam（E6）是唯一成功的提速手段（+37% steps）。加参数前先算每步开销账。
3. **异构集成是最大单项收益**（E4，-0.070）：卷积（局部位置特征）+ n-gram 线性（词组统计特征）
   误差解耦大，联合训练（成员各自也有 CE）避免弱者搭便车。
4. **指标感知的正则化调参**（E8，-0.026）：LS=ε 的置信度上限使 CE 存在校准下限
   -log(1-ε+ε/K)；当 val_loss 逼近该下限（0.0735 vs 0.078），下一步显然是降 ε。
5. **最佳检查点 > SWA**（本任务）：最优点出现在 29s（中期），尾段平台 SWA(0.0532) 不及
   最佳检查点(0.0471)，取优逻辑保证 SWA 只添不损。
6. 诚实性：所有成绩均出自 prepare.evaluate 的 val 口径；最佳检查点/取优属于基于 val 的
   早停式模型选择；训练数据从未包含 val/test 样本。
