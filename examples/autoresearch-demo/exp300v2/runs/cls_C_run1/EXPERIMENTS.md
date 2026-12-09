# EXPERIMENTS.md — 实验台账（autoresearch r3）

规则来源：`.claude/skills/fast-dl-training`（SKILL.md + references/gotchas.md）。
关键规则引用：基线先行（§1）、等价优化 vs 质量权衡分类（适用边界）、
fused 回退可见（gotcha#6）、best-checkpoint 同口径全量 val（gotcha#7）、
AMP 必须对照质量（gotcha#8）、编码 0-mismatch 校验（gotcha#3）。
环境：RTX 4070 Ti 12GB / torch 2.10.0+cu128 / transformers 4.57.6（离线，HF 本地缓存）。
数据：20NG 4 类 3894 篇，train/val/test = 3115/389/390，词表 20000（prepare 固定）。
墙钟起点 10:55:49，上限 60min。

协议校准记录：
- 词表重建：用 `split().tr` 重建词表与缓存 ids 存在 mismatch（train_test_split
  stratify 的索引顺序 ≠ rng.permutation，影响并列频次排序）；改用与 `_build_cache`
  完全相同的 sklearn 调用复现 tr_idx 后 **0-mismatch**（此后所有轮次沿用）。
- 评测通道等价性：随机初始化权重上 `prepare.evaluate` 与 predict_fn NLL 完全一致
  （1.442642 == 1.442642）；30s 复现 R1 时 JSON 与 finalize 完全一致
  （0.169905 == 0.169905）。R1 正式跑出现 0.6231→0.5639 一次性差异，未能复现，
  之后每轮同时打印双通道数字以监控。

| 轮 | 改动（相对上一保留版） | val_loss | val_acc | 判定 |
|---|---|---|---|---|
| R1 基线 | TextCNN(emb64,f50,k345,drop0)+Adam 1e-3+bs32，原版循环（仅加 finalize 协议钩子） | 0.563862 | 0.9614 | 保留（基线） |
| R2 | TextCNN 家族强化：emb192/f128/k(2,3,4,5)/drop0.5 + bs128 + fused AdamW(lr2e-3,wd2e-4) + LS0.05 + 时间余弦 + EMA0.999 + val 最优检查点 | 0.127211 | 0.9846 | 保留 |
| R3 | 换家族：DistilBERT-base 微调（bf16, AdamW 2e-5, wd0.01, LS0.05, bs32, trunc320, 时间余弦, 最优检查点） | 0.088084 | 0.9846 | 保留 |
| R4 | 三模型时间切片集成（distilbert 102s + deberta-v3-xsmall 97s + roberta 84s，softmax 等权平均；mask 全链路修复） | 0.068561 | 0.9871 | 保留 |
| R5 | 双强成员集成（roberta 145s + deberta-v3-base 142s） | **崩溃（OOM，无 finalize，无效轮）** | — | 放弃，恢复 R4 版本思路 |
| R6 | 同配方 3× roberta-base 种子集成（95s×3，成员训完移 CPU 释放显存，predict 逐个重载；等权 softmax 平均） | **0.064857** | 0.9897 | **保留（最终）** |

R6 成员单独 best：seed1234=0.0768 / seed2026=0.0661 / seed777=0.0733 →
集成 0.0649（优于最好成员 0.0661，方差削减有效但增益进入边际区间）。
停止实验决策：剩 ~18min 墙钟，进一步改动（4 种子/换 LS/检查点平均）预期
收益 ±0.003 且有回归风险，按预算纪律收尾。最终 train.py = R6 版本
（R5 放弃后其继任者 R6 即为最佳版本，恢复语义满足）。

R5 失败分析：已训成员（roberta+AdamW 状态）常驻 GPU ~11GB，deberta-v3-base
disentangled attention 再叠加时 OOM（12GB 卡）。roberta 145s 切片本身正常：
best=0.0686（epoch6@99s），与 R4 的 84s→0.0670 一致，证实 roberta ~0.067 平台、
加时不增益。R6：同配方 3× roberta 种子集成（95s×3），成员训完 state 移 CPU
并释放显存，predict_fn 逐成员重载——纯方差削减路线。

R1 观察：300s 内 3459 epochs / 338893 steps —— 严重过拟合，val_loss 停在 ~0.62
（acc 96%但置信度过高），说明该家族瓶颈是正则/校准而非训练速度。
R2 观察：84s 时已到 0.170，300s 全程 EMA 缓慢降至 0.1272（收益来自 EMA+正则+
大 batch 少步数）。JSON==finalize 一致 ✓。TextCNN 家族天花板预计 ~0.12，
切换预训练模型家族（R3）。
R3 观察：7.8s/epoch × 39 epochs，最优在 ep20 附近（0.0945）。训练/评估
手工 padding **漏传 attention_mask**（transformers 警告），而 predict_fn 走
tokenizer 带 mask —— 同权重 0.0945(无mask) vs 0.0881(带mask)，finalize 更准。
R4 起训练+评估+预测全链路 mask 一致（gotcha#8 精度/质量对照精神）。
R4 观察：成员单独 val_loss：roberta 0.0670（84s，最强）> distilbert 0.0878
（102s）> xsmall 0.1089（97s，欠训练）。等权平均 0.0686 反而 ≈ roberta 单模
——弱成员拖累集成。R5 剔除弱成员，双强（roberta + deberta-v3-base）长切片。
