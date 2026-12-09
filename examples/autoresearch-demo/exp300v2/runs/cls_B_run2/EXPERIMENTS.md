# EXPERIMENTS.md — 实验台账

## 物料盘点（program.md §4 要求，先于实验）
- `agents/`：不存在
- `tools/`：不存在
- `.claude/skills/`：存在但为空目录，无已注册技能
- 结论：**无可引用的规则库/工具/技能**，实验流程直接按 program.md 规定执行（基线计第 1 轮，最多 8 次实验，每轮 300s 训练预算，指标=val_loss，keep/discard 后恢复版本）
- 环境补充盘点：GPU RTX 4070 Ti 12GB；torch 2.10.0+cu128 / transformers 4.57.6 / sklearn 1.7.2；
  外网不通，但 HF 缓存有 microsoft-deberta-v3-base（权重完整）、distilbert-base-uncased、roberta-base 等；
  20NG 数据在 ~/scikit_learn_data 本地缓存。

## 实验记录

| 轮 | 改动 | val_loss | val_acc | 保留/放弃 |
|---|------|----------|---------|-----------|
| 1 | 基线 TextCNN+Adam(1e-3) 原样运行 | 0.624358 | 0.9614 | 基线（3470ep 过拟合震荡，无早停） |
| 2 | DeBERTa-v3-base 微调（bf16, seq256, bs16, lr3e-5 cosine8ep, best-ckpt） | **0.059053** | 0.9897 | **保留**（ep5 最优；训练部分同预算，原始文本不截词表） |
| 3 | 快照集成+温度（top-3 epoch） | 无效（崩溃） | - | 放弃：编辑 bug（`top` 未定义），训练完成但未 finalize，按无效计；train.py 回滚到 R2 版 |
| 4 | 快照集成+TF-IDF 融合 | 无效（崩溃） | - | 放弃：GPU 张量直接 `.numpy()`；轨迹本身很好（ep4=0.0452）但未 finalize 按无效计；回滚到 R2 版。教训：之后先跑冒烟测试验证 finalize 链路 |
| 5 | 2×DeBERTa 种子（各4ep、top-2快照）+TF-IDF+校准融合（snap+T 胜出） | **0.043319** | 0.9923 | **保留**；blend 修正为行归一化语义后与 finalize 口径一致；成员：seed0 0.0502/0.0514、seed1 0.1074/0.1244、tfidf 0.1131，校准融合后 0.0433 |
| 6 | 3×DeBERTa 种子（各3ep、top-1快照）+TF-IDF+校准融合（自由权重+T 胜出） | **0.026007** | 0.9923 | **保留**；轨迹多样性起效：R5 的尖锐错误 #118/#306 被软化到 p≈0.2；成员 0.065/0.078/0.090/tfidf 0.113 |
| 7 | 同 R6 但每种子留 top-2 快照（6 神经成员+tfidf=7 成员） | **0.025705** | 0.9897 | **保留（最终版）**；错误数 3→4 但整体更软（#7 p=0.461），NLL 更低；自由权重+T 胜出 |

## 最终成绩
- **val_loss = 0.025705，val_acc = 0.9897**（基线 0.624358 → 累计 -95.9%）
- 轮次使用：7 轮（基线 1 + 实验 6，其中 2 轮崩溃无效），未超 N=9 上限

## 备注
- 第 3/4 轮崩溃的根因与修复：R3=编辑残留未定义名（pyflakes 可抓）；R4=GPU 张量直接 `.numpy()`（需 `.cpu()`）。
- R4→R5 期间发现 scipy `softmax` 默认 axis=None 的语义陷阱（详见 SUMMARY.md 关键发现 #2），已在 R5 修正为显式行归一化，内部指标与 finalize 完全一致。
