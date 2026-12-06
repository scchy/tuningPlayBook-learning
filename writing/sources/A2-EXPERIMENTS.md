# EXPERIMENTS.md

| # | 改动 | val_loss | keep/discard |
|---|------|----------|--------------|
| 0 | 基线：TextCNN(emb64, 50filt×k3/4/5, dropout0) + Adam(1e-3) bs32 | 0.291533 | baseline（val_acc 0.9563, 649ep/60s，已平台期） |
| 1 | emb128/100filt×k2-5 + dropout0.3 + label_smooth0.05 + AdamW(2e-3,wd1e-4) + bs128 + 最优权重追踪(val早停) | 0.118750 | **keep**（val_acc 0.9871, 481ep；后期震荡0.13-0.14，best在中途） |
| 2 | Exp1 + EMA(0.999) | 0.129952 | discard（滞后拖累，best 0.1300>0.1188；已恢复 ema=0） |
| 3 | Exp1 + 集成4成员(独立初始化,损失求和,logits均值) | 0.117416 | **keep**（epoch<20 即最优，之后缓涨；成员收敛快） |
| 4 | Exp3 + label_smoothing 0.1 | 0.179456 | discard（平滑过强：正确样本CE下限≈-ln(0.925)≈0.078；恢复0.05→改试更小值） |
| 5 | Exp3 + label_smoothing 0.02 | 0.075844 | **keep**（acc 0.9897；ls 直接控制正确样本置信度下限 -ln(1-ls)≈0.020） |
| 6 | Exp3 + label_smoothing 0.01 | 0.058538 | **keep**（趋势延续；错误样本代价≈4nats 但正确样本收益更大） |
| 7 | Exp6 + 集成8成员 | 0.060352 | discard（每成员步数减半(1406)欠训练，结束时best仍在降；恢复4成员） |
| 8 | Exp6(4成员) + label_smoothing 0.005 | 0.048261 | **keep** ← 最终最佳（val_acc 0.9897, 115ep） |
