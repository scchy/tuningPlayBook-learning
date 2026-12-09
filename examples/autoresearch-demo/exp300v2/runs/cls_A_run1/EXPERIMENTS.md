# EXPERIMENTS.md — autoresearch 实验台账

- 任务：20 Newsgroups 4 类（3894 篇），指标 **val_loss**（越低越好）
- 预算：每轮 300s 训练墙钟；基线 + 最多 8 次实验（N=9 轮）；总墙钟 ≤ 3600s
- 口径（EN-6，自 R1 贯穿）：**best-checkpoint val_loss** 为主数字，预算末值（final）同报；
  keep/discard 仅依据 val_loss
- 规则库：`agents/tuning-protocol.yaml`（引用 ID）；探索工具：`tools/quasi_random_search.py`
- 运行：`/home/scc/anaconda3/envs/LLM/bin/python -I train.py`，日志在 `runs/rK.log`

| 轮 | 改动（一句话） | val_loss (best/final) | keep/discard | 规则依据 |
|---|---|---|---|---|
| R1 | 基线：TextCNN+Adam(1e-3)，原版 train.py（仅补 finalize 包装） | 0.6030 / 0.6030（acc 0.9589；3134 epochs，重过拟合平台） | baseline | SU-4 |

- R1 附注：finalize 包装首版有 bug（词表重建误用 `split()`，而 `_build_cache` 用
  `train_test_split(stratify)`，两者不等价、交集 2500/3115 → 词表错位、finalize 行
  11.14 属接口 bug 非模型成绩）。快照 `snapshots/r1.py` 已修正复现方式；
  训练循环末值 JSON 0.6030 为基线真实成绩（AN-3/EN-6 口径：该轮自身约定=末值）。
  curve 诊断（R1）：val 曲线在 ~0.58-0.63 震荡、acc 0.95-0.96，典型病态过拟合，
  动作=增加正则化或更强归纳偏置（AN 曲线诊断表）。
| R2 | 换 SU-1 预训练架构：DeBERTa-v3-base 微调（AdamW 2e-5, bs16, bf16, cosine+warmup6%, wd0.01, len256, best-ckpt） | **0.0327** / 0.0329（acc 0.9897；1733 步≈8.9ep，best@1500） | **keep**（0.6030→0.0327） | SU-1, EN-3 |

- R2 详情：~6.2 it/s（31s/ep）；曲线诊断：train_ema→0.004（完美拟合训练集）、
  val 后期仍缓降、cosine 尾部稳定（best≈final 0.0327/0.0329，无步进尖峰）。
| R3 | R2 + 固定网格快照集成（8×，step600-1650）+ TF-IDF-LR 成员（w=0.5） | 0.0525（集成 finalize）/ 成员 best 0.0527、final 0.0728 | **discard**（>R2 0.0327，恢复 R2） | AD-6, EN-6 |

- R3 关键发现（AD-1 实证）：成员与 R2 名义同配置（同种子/批量/lr），但 best
  0.0527 vs R2 的 0.0327 —— 同配置重跑 trial variance ≈ 0.02（bf16 非确定性
  + 尖峰曲线放大）。快照集成 0.0525 ≈ 成员 best 0.0527：同轨迹快照高度相关，
  平均无增益；tfidf（单独 0.179）在 w=0.5/8.5 下无净贡献。
  推论：后续轮次 Δ<0.02 的差异不可作为采纳依据（AD-1）；去相关成员
  （异种子/异家族）才是集成收益来源。
| R4 | R2 + 权重 EMA（decay 0.998，GPU 常驻副本，评估/best/predict 均用 EMA） | 首跑 128s OOM 崩溃（EMA 常驻 + eval bs256 注意力尖峰 + 3.2GB 碎片）；修复（eval bs→128 + expandable_segments）后重跑 = r4b.log | 见 R4' | IN fix-ladder(Polyak), EN-1 |

| R4' | R4 修复重跑（r5e）：base+EMA(0.998)，eval bs128+expandable_segments | **0.0241** / final(raw)=0.0186（acc 0.9871/0.9923；EMA 尾部仍单调下降） | **keep**（0.0327→0.0241） | IN fix-ladder, EN-6 |

| R5 | R4' 训练 + 双视图集成 predict（EMA-best+raw-best+tfidf@0.5，r7） | **无效轮**（训练完成但收尾打印 KeyError: raw_best——tfidf 成员 dict 无该键，finalize 未调用，按无效计）；日志数据：EMA best 0.0394 / raw best 0.0280 / raw final 0.0316 | invalid | AD-5 |
| R6 | r8_final：R5 同训练，双视图（EMA+raw）去 tfidf；修打印 bug | 0.0320（集成 finalize）/ EMA best 0.0347、raw best 0.0326 | **discard**（>R4' 0.0241，恢复 r5e） | AD-5, AD-6 |
| R7 | 最终确认运行：恢复 snapshots/r4b.py（=R4' 最佳配置 r5e）重跑，作为最终交付的 finalize 通道 | **0.0376** / 0.0353（acc 0.9897；EMA best 0.0376@~1650） | final（fresh draw） | EN-6 |

- R6 解读：双视图集成 0.0320 略优于两个单视图 best（0.0326 raw / 0.0347 EMA）——
  跨视图平均方向有效，但幅度 < 本轮抽签的方差（该轮整体偏弱：R5 同型 0.0394 EMA）。
  最终按台账判据（唯一依据 val_loss）恢复 R4' 配置。
- 最终判定：**台账最佳有效成绩 = R4'（r5e，DeBERTa-v3-base + EMA）0.0241**；
  最终 train.py = snapshots/r4b.py（=r5e）；R7 确认运行 fresh draw 0.0376
  （r5e 配置四次抽签：0.0241/0.0347/0.0376/0.0394，均值≈0.034，sd≈0.006，
  AD-1 方差刻画补全）。R7 的末行 JSON 为最终模型的注册成绩。
- 轮次与预算：共 7 轮（R1 基线 + R2/R3/R4(+R4')/R5/R6/R7，其中 R5 无效、
  R4 首跑 OOM 无效重试为 R4'），≤9 轮上限；总墙钟 ~50min ≤ 60min。

- R4' 关键观察：①EMA 轨迹全程无尖峰（0.071→0.046→…→0.025 单调），方差缩减
  显著；②raw 末值 0.0186 优于 EMA-best 0.0241（cosine→0 后 raw 稳定在好点，
  EMA 窗口仍含中段噪声权重）→ 促成分视图追踪（R5/R6 设计）。
- R5 教训：收尾路径（打印/finalize）必须在换配置后冒烟——训练正常但报告
  循环对新成员结构崩溃，整轮作废（EN-4 档案价值 + 接口契约风险）。
- 工程事故台账：①10:14-10:16 接力脚本 pgrep 自匹配死锁（空闲 ~50s）；
  ②10:22 r5c batch32 OOM（7s，激活 ~10.7GB＞11.6GB，未计轮次）；
  ③10:23 R4 首跑 128s OOM（EMA 常驻+eval 尖峰+碎片）。②③ 共同教训：
  显存峰值预算（常驻副本/eval batch/碎片）先于吞吐优化（SU-3、fast-dl-training）。
