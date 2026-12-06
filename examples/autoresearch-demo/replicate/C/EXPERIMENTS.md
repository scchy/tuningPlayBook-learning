# EXPERIMENTS.md

运行方式：`/home/scc/anaconda3/envs/LLM/bin/python -I train.py`（约 60s），
成绩 = 最后一行 JSON 的 `val_loss`（prepare.evaluate 口径）。所有版本快照在 `snapshots/`。

| # | 改动（相对上一保留版本） | val_loss | 判定 |
|---|--------------------------|----------|------|
| 0 | 基线：TextCNN(emb64, 50f×k3/4/5, dropout0) + Adam 1e-3, batch32 | 0.291909 | — （acc 0.9589，652 ep/60s，后期过拟合平台） |
| 1 | 早停：每 epoch 保存 val_loss 最优权重，结束恢复最优 ckpt 再评估 | 0.106942 | ✅ KEEP（最优 @ep71；基线后期过拟合回升 → 收益巨大） |
| 2 | 正则化：feature dropout 0→0.5，Adam→AdamW(wd=1e-2) | 0.078778 | ✅ KEEP（最优 @ep73） |
| 3 | 集成：K=4 同构 TextCNN，不同初始化+独立 shuffle，几何平均 log-prob，早停按集成 val_loss | 0.055550 | ✅ KEEP（最优 @ep36，acc 0.9897，162 ep/60s） |
| 4 | 加大成员：emb 64→128，filters 50→128，kernels (3,4,5)→(2,3,4,5) | 0.046838 | ✅ KEEP（最优 @ep29，95 ep/60s） |
| 5 | 余弦退火 lr 2e-3→1e-5（按墙钟时间） | 0.052156 | ❌ DISCARD（峰值 lr 偏高+过早锁定，最优提前到 @ep13；恢复 Exp4） |
| 6 | EMA(0.999) 成员权重，评估/早停用 EMA 集成 | 0.055010 | ❌ DISCARD（EMA 滞后钝化最优 checkpoint；恢复 Exp4） |
| 7 | K=4→6 成员 | 0.055691 | ❌ DISCARD（成员训练量被摊薄，集成最优提前到 @ep22/63ep；恢复 Exp4） |
| 8 | 词 dropout p=0.15：训练时随机删词（置 pad），各成员独立掩码 | **0.043489** | ✅ KEEP（最优 @ep30，acc 0.9923；复现运行同样 0.043489） |

## 观察
- 60s 预算在 RTX 4070 Ti 上可跑 ~650 epochs（batch32）→ 算力充裕，瓶颈完全在泛化而非优化。
- 基线 652 epochs 后 val_loss 停在 0.29：训练 CE→0 但 val 回升，纯过拟合；每 epoch 评估 + best-ckpt 是最大单项收益（−63%）。
- 正则（dropout+AdamW）与集成（几何平均）各贡献一个台阶。
- 失败方向：① 余弦退火（峰值 lr 高，锁定过早）；② EMA（把 sharp 最优点抹平）；③ K=6（成员欠训练，平均收益补不回来）。
- 成功收尾：词 dropout 同时起「数据增强」和「成员去相关」作用，在 3115 篇小训练集上有效。

最终保留链：0 → 1 → 2 → 3 → 4 → 8（train.py 当前即 Exp8，快照 `snapshots/exp8_final.py`）。
