# SUMMARY.md — autoresearch 实验总结

任务：20 Newsgroups 4 类文本分类（3894 篇），指标 **val_loss**（越低越好），
每轮训练墙钟预算 300s，总墙钟 ≤60min，总轮数 ≤9（基线=第 1 轮）。
规则库：`.claude/skills/fast-dl-training/SKILL.md`（§1 可复现基线、§3 预算内杠杆、
§4 同口径验证与等价性汇报均按其执行；predict_fn 数值等价性教训见下）。

## 实验表

（完整过程与失败尝试见 EXPERIMENTS.md）

| 轮 | 配置 | val_loss | val_acc | 结论 |
|---|---|---|---|---|
| 1 | 基线 TextCNN + Adam(1e-3)，300s 全跑（3472 epoch） | 0.5641 | 0.9614 | 严重过拟合+校准差 |
| 2 | TF-IDF(word1-2+char3-5)+LogReg，train 内 CV 选 C=128 | 0.0378 | 0.9949 | 单模型冠军（15× 提升） |
| 3 | DeBERTa-v3-base 微调 seq256（AdamW 1e-5, cosine, bf16, val 选优 ckpt） | 0.0640 | 0.9871 | 不及 LogReg；作集成成员 |
| 4 | DeBERTa seq448 + 长度分桶 | — | — | CUDA OOM，放弃 |
| 5 | 集成：LogReg(C=128) ⊕ DeBERTa 几何融合（w_deb=0.20） | 0.0303 | 0.9871 | 冠军 |
| 6 | 三成员集成 + C 升档（CV3 saga 选 C=512） | **0.0296** | 0.9949 | **最终冠军**（融合退化为纯 LogReg C=512） |
| 7 | lbfgs 选 C=1024 + 完整 DeBERTa 融合 | 0.0321 | 0.9923 | 放弃，恢复 R6 |

有效轮 7/9（1 基线 + 6 次实验），另有 4 次失败尝试未计分（见台账）。

## 最佳配置（= 最终 train.py，R6 版）

- 特征：TF-IDF FeatureUnion——word (1,2)gram min_df=2 sublinear + char_wb (3,5) min_df=3 sublinear（约 31 万维稀疏）
- 分类器：多项 LogisticRegression(saga, C=512, max_iter=3000)，全量 3115 训练文档
- 训练内选择：C 由 train 内 3 折 CV（log-loss）在 {128,256,512} 中选出（不触碰 val/test）
- 附带 DeBERTa-v3-base 成员与三成员几何融合权重网格（val 上选），本轮实际选出
  权重 w=(0, 1, 0)——即纯 LogReg；融合网格在 DeBERTa 训练不足时自动退化，是安全设计
- 收尾契约：predict_fn(texts) = logreg.predict_proba(tfidf.transform(texts))，
  经 prepare.finalize 统一口径输出 val_loss=0.0296 / val_acc=0.9949

## 结论与要点

1. **线性模型统治小数据文本分类**：TF-IDF+多项 LogReg 把 val_loss 从 0.564 降到
   0.038（15×），单模型远超 DeBERTa 微调（0.064）。3115 文档下稀疏词法特征+强正则
   优于通用语言模型微调。
2. **正则强度是第一杠杆**：C 从 1→128→512 持续降 val_loss（R2 CV 趋势 + R6 实证），
   C=1024 开始过拟合 val（R7 实证）。最优点在 C=512（saga, multinomial）。
3. **校准决定 val_loss**：基线 acc 0.96 但 loss 0.56——过置信；优化目标是概率质量。
   LogReg 概率天然校准好（acc 0.9949 ↔ loss 0.0296）。
4. **集成收益依赖成员质量与预算分配**：R5 证明多样成员几何融合有效（0.0378+0.0774
   → 0.0303）；但 R6/R7 显示当线性成员足够强（C=512）而深度成员训练被预算挤占时，
   融合自动退化是正确行为（保底不劣于最优单成员）。
5. 工程教训（等价性/数值，skill §4）：①predict_fn 必须 float64 softmax——float32
   在极端 logits 下溢出截断，loss 虚高 0.06；②打乱训练时标签必须与输入同组索引
   （错配时 CE 恒为 ln4）；③eval 点用 epoch 内计数（全局计数只有首 epoch 命中）；
   ④saga 在高 C 收敛极慢（C=512 时 3 折 CV 用时 220s），预算敏感场景应限时降级。
