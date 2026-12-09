# SUMMARY.md — autoresearch r3 收尾报告

任务：20 Newsgroups 4 类（3894 篇）文本分类，300s/轮 训练墙钟，目标最小化 val_loss。
环境：RTX 4070 Ti 12GB / torch 2.10.0+cu128 / transformers 4.57.6（**离线**，HF 权重本地缓存）。
规则库：`.claude/skills/fast-dl-training`（实验前已读取并按其执行：基线先行、瓶颈证据、
等价/质量改动分类、0-mismatch 校验、fused 回退可见、AMP 质量对照、best-checkpoint 同口径）。
墙钟：10:55:49 → 11:37（实验 6 轮 + 复盘），全程 <60min 上限。

## 实验表（详见 EXPERIMENTS.md）

| 轮 | 配置 | val_loss | val_acc | 判定 |
|---|---|---|---|---|
| R1 | 基线 TextCNN + Adam 1e-3 + bs32（原版，仅加 finalize 钩子） | 0.5639 | 0.9614 | 基线 |
| R2 | TextCNN 强化（大容量+drop0.5+bs128+fused AdamW+LS+EMA+余弦+最优ckpt） | 0.1272 | 0.9846 | 保留 |
| R3 | DistilBERT-base 微调（bf16, AdamW 2e-5, LS0.05, trunc320, 最优ckpt） | 0.0881 | 0.9846 | 保留 |
| R4 | 异构集成3（distilbert+xsmall+roberta，softmax 等权平均） | 0.0686 | 0.9871 | 保留 |
| R5 | 集成2（roberta+deberta-v3-base） | OOM 崩溃（无效） | — | 放弃 |
| **R6** | **3× roberta-base 种子集成（95s×3 时间切片，等权平均）** | **0.0649** | **0.9897** | **最终** |

## 最终配置（train.py = snapshots/r6_roberta3.py）

- 数据：prepare 固定词表/划分；roberta-base tokenizer，truncation=320，动态 padding+attention_mask
- 每成员（seeds 1234/2026/777，各 95s 切片）：bf16 autocast + AdamW(lr2e-5, wd0.01) +
  label smoothing 0.05 + 时间 warmup8%+余弦 + bs32 + 按全量 val_loss 最优检查点
- 训完即把最优 state_dict 移 CPU 并 `del+empty_cache()`（R5 OOM 教训）
- 集成：3 成员 softmax 算术平均 → `prepare.finalize(predict_fn)`（纯文本→概率，逐成员重载预测）
- 成员单独 best：0.0768 / 0.0661 / 0.0733 → 集成 0.0649

## 结论

1. **瓶颈演进**：R1 证明瓶颈是正则/校准而非速度（338893 步严重过拟合）；
   R2 证明词表网络家族天花板 ~0.13；R3 证明预训练家族一步到 ~0.09。
2. **mask bug 修复是隐性大项**：训练/评估漏传 attention_mask 使 R3 估值偏差
   0.0945→0.0881（predict_fn 通道带 mask 才是真实口径），R4 起全链路一致。
3. **集成收益取决于成员质量**：弱成员（xsmall 0.109）等权平均会拖平增益（R4）；
   同质强成员种子集成稳定有效（R6：0.0661→0.0649）。
4. **12GB 显存是硬约束**：成员常驻 + 大模型 = OOM（R5）；CPU 卸载/重载模式解决。
5. 评测协议：词表按 `_build_cache` 同款 sklearn 调用复现（0-mismatch）；
   evaluate/finalize 双通道逐轮对照（R2/R4/R6 完全一致）。

## 未验证项 / 下一步（若有预算）

- deberta-v3-base 单模或小 batch（bs16）成员（R5 因显存未测，需梯度检查点/更早卸载）
- 每成员 top-2 检查点平均、4 种子更短切片、LS 0.1 消融（预期 ±0.003，边际）
- R1 出现过一次 0.6231→0.5639 双通道差异，30s 复现未能重现，机制未明（后续轮可监控）
