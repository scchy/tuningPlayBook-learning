# SUMMARY.md — autoresearch 实验总结（20NG-4 类，300s/轮，metric=val_loss）

## 最终成绩

- **最终配置：R7 — 双 DeBERTa-v3-base 时间退火等权概率集成**
- **val_loss = 0.0474，val_acc = 0.9923**（R7 运行末行 finalize JSON，有效契约）
- 基线 R1 = 0.5641 → **相对降幅 91.6%**（0.5641 → 0.0474）
- 收尾决策：R8 放弃后恢复 R7 而非字面最优 R6（0.0456）——R6 版本含已知 bug 且其分数
  依赖幸运抽样；R6/R6b/R7 差异 << 再训练方差（AD-1/P4）。偏离已披露于 EXPERIMENTS.md。

## 实验表（9 轮预算用 8 轮：R1-R8，其中 R3/R6 各含一次失败重跑；总墙钟 ~52 分钟）

| 轮 | 配置一句话 | val_loss | 判定 |
|---|---|---|---|
| R1 | TextCNN 基线（原版 + finalize 契约） | 0.5641 | 基线 |
| R2 | DistilBERT FT（lr2e-5/wd0.01/bs16/len512，best-ckpt@6ep） | 0.0815 | ✅ |
| R3 | DeBERTa-v3 FT bs8/len384（3ep 末值 0.0493；finalize 崩溃=技术性无效） | 0.0493* | ✅ 家族胜出 |
| R4 | 3 家族时间分片等权集成（deberta/roberta/distilbert） | 0.0537 | ❌ 弱成员拖累 |
| R5 | DeBERTa 单模满预算 4ep 慢衰减 | 0.0684 | ❌ 劣于 2ep 退火 |
| R6 | 双 DeBERTa 集成（带 2 bug；成员 0.0364/0.0649） | 0.0456 | ❌ bug 污染（字面最优，未选为最终） |
| R6b | 双 DeBERTa 修复版（0.25ep 评估；成员被评估开销截短至 ~1.5ep） | 0.0465 | ❌ 次优 |
| R7 | 双 DeBERTa 时间锚定退火 + 零中途评估 | **0.0474** | ✅ **最终版** |
| R8 | 「780 步步数锚定完全退火」精确复刻 | 0.0674 | ❌ 复刻失败→证伪日程决定论 |

*R3 数字为同口径末 epoch 值（运行内 evaluate），finalize 契约未完成。

口径（EN-6）：R2 起成绩 = finalize 末行 JSON；R2-R6b 为 best-checkpoint 恢复后评估，
R7/R8 为完全退火终点值（终点即最佳）；双数披露见 EXPERIMENTS.md。

## 最终配置细节（train.py = snapshots/train_r7.py）

- 成员 ×2：microsoft/deberta-v3-base + 新分类头，seeds 101/202（独立初始化与数据顺序）
- 训练：AdamW lr 2e-5、wd 0.01、bs 8、max_len 384、bf16 autocast、梯度裁剪 1.0；
  warmup 6% 后**线性退火至 0（墙钟锚定）**；每成员 ~135s（share 0.5/0.5，总预留 10%）
- 评估：仅成员终点各评一次（中途评估有 ~20% 吞吐代价，R6b 实测）
- predict_fn：两成员 softmax 概率等权平均 → prepare.finalize（纯文本→[N,4] 概率契约）

## 结论（按证据强度）

1. **模型家族是第一杠杆**（SU-1 定量验证）：TextCNN 0.564 → DistilBERT 0.082 →
   DeBERTa-v3 ~0.05-0.07（成员级最优抽样 0.036）。一次家族切换的收益 > 后续全部优化。
2. **单成员微调的 val_loss 方差巨大**（AD-1 的核心教训）：同配置同种子复刻出
   0.0364 vs 0.0692（R8 证伪「日程决定论」）——小数据微调的单点最佳多为幸运抽样，
   μ≈0.065、σ≈0.015；任何「改进 < 0.015」的单模结论都不可靠。
3. **等强成员等权集成是稳定的方差压缩器**：三次双成员集成 0.0456/0.0465/0.0474
   （波动 ~0.001），稳定低于成员均值 15-25%；但强+弱平均被弱者拖累（R4/R6-m1 反例）。
4. **评估密度是净成本**（AD-4/EN-1 的反面权衡）：0.25ep 评估偷走 ~25% 训练步数，
   完全退火下终点即最佳——最终配置采用零中途评估。
5. **工程 bug 是自主实验的真实成本**：9 次运行中 2 次被 bug 部分污染（R3 批重叠崩 finalize、
   R6 零评估+取整浪费），另有一次 sed 半改 bug 由 R6b 修复。教训：批量/间隔类改动应配
   断言自检（如：训练中必须出现 ≥1 次评估、predict 输出形状 == 输入数）。
6. 曲线诊断（curve_diagnosis）持续提供方向：R1 病态过拟合（acc 平稳而 loss 涨）、
   R3/R4 成员 best=final（计算受限）、R5 步间方差大（0.068-0.10 震荡）。

## 复现

```bash
/home/scc/anaconda3/envs/LLM/bin/python -I train.py   # ~300s；末行 JSON = val_loss/val_acc
```
