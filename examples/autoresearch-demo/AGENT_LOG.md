# AGENT_LOG — ar20ng_textcnn 自主研究循环

依据 `program.md` 执行；规则 ID 引用 `agents/tuning-protocol.yaml`（tuning-playbook 技能）。
预算：每次实验 60s 墙钟；指标：最终 val_loss（越低越好）；keep 阈值：比当前最佳低 ≥ 0.002。

## EDA（prepare.py + 补充统计）

- 任务：4 类 20newsgroups 文本分类（comp.graphics / rec.sport.baseball / sci.space / talk.politics.mideast）
- 规模：3894 docs，train/val/test = 3115/389/390，类别均衡（各 ~25%），均匀猜测 CE = ln4 ≈ 1.386
- 长度：mean≈180 tokens，**35% 文档截断到 MAX_LEN=256 上限**；`<unk>` 占比 ~3.8%，`<pad>` 占比 ~30%
- 词表：20000（min_freq=2，仅用 train 统计）
- 硬件：RTX 4070 Ti 12GB；batch=32 时 60s 可跑 ~700 epochs（68k 步）→ **大量过训练空间，最终 val_loss 由过拟合程度主导**
- 约束确认：`prepare.py` 未动；评估口径 = `prepare.evaluate`（val 划分，batch 512）

## exp000 — 基线（keep，成为初始最佳）

- **改动**：无（仓库给定 TextCNN：emb 64 / filters 50×{3,4,5} / dropout 0.0 + Adam lr=1e-3 / batch 32）
- **预期**：SU-4 检查——简单、快速、远优于随机（CE 1.386）
- **结果**：`val_loss=0.304326, val_acc=0.9589, epochs=698, steps=68386, seconds=60.0`
- **决策**：keep（基线即最佳 0.304326）
- **曲线解读（curve_diagnosis）**：训练后期 val_loss 从 ~0.294 缓慢爬升至 0.304（acc 稳定在 0.959）→
  「验证错误中途开始上升 → 病态过拟合」→ 动作：**增加正则化（dropout/权重衰减）**，
  而非缩小模型。这是下一轮实验方向。
- 登记：review-experiment `exp000`，tags `[baseline, textcnn]`

## exp001 — dropout 0.0 → 0.5（discard）

- **改动**：`HIDDEN["dropout"] 0.0 → 0.5`（单变量）
- **预期**：依据 curve_diagnosis（过拟合 → 增加正则化），Kim 2014 默认 0.5；期望最终 val_loss 下降 ≥ 0.002
- **结果**：`val_loss=0.304622, val_acc=0.9640, epochs=679`——val_acc +0.005 但 val_loss 反升 0.0003
- **决策**：discard（阈值未达），从 exp000 快照回滚
- **发现**：~700 epochs 长训练下 dropout 无法阻止记忆化；acc 与 loss 出现分化（conf 锐度问题而非错误分类问题）。正则化阶梯下一步：weight_decay
- 登记：`exp001`，tags `[dropout]`，parent `exp000`

## exp002 — weight_decay 0.0 → 1e-3（keep，新最佳 0.106369）

- **改动**：`OPTIM["weight_decay"] 0.0 → 1e-3`（单变量，从基线出发）
- **预期**：正则化阶梯第二档；对 embedding（1.28M/1.41M 参数）施加持续收缩，压制 700-epoch 记忆化
- **结果**：`val_loss=0.106369, val_acc=0.9614, epochs=688`——比基线降 **0.198**；曲线尾部平稳（0.106±0.001），过拟合爬升消失
- **决策**：keep，快照 `exp002_wd1e-3.py`，新最佳 0.106369
- **解读**：curve_diagnosis 的正则化动作命中；wd 对该任务的收益比 dropout 大两个数量级。
  依据 AN-1 思路，wd 轴尚未知边界——下一步沿对数轴探 1e-2
- 登记：`exp002`，tags `[weight_decay]`，parent `exp000`

## exp003 — weight_decay 1e-3 → 1e-2（discard）

- **改动**：`OPTIM["weight_decay"] 1e-3 → 1e-2`（单变量）
- **预期**：AN-1 对数轴向上探边界
- **结果**：`val_loss=0.228908, val_acc=0.9434`——比 exp002 差 0.122，acc 明显受损
- **决策**：discard，回滚到 exp002
- **解读**：过度正则化。wd 轴当前三点：0 → 0.304，1e-3 → 0.106，1e-2 → 0.229；
  谷底在 1e-3 与 1e-2 之间偏 1e-3 一侧，或 1e-3 以下。下一步试对数中点 3e-3 定界
- 登记：`exp003`，tags `[weight_decay]`，parent `exp002`

## exp004 — weight_decay 1e-3 → 3e-3（discard）

- **改动**：`OPTIM["weight_decay"] 1e-3 → 3e-3`（单变量）
- **预期**：对数中点定界
- **结果**：`val_loss=0.113315, val_acc=0.9589`——比 exp002 差 0.007
- **决策**：discard，回滚到 exp002
- **解读**：wd 轴四点：0→0.304，1e-3→0.106，3e-3→0.113，1e-2→0.229。1e-3 近似最优，
  继续加密 wd 采样预期收益 < 0.01。依据 `adam_budget`（试验 <10 次优先调 learning_rate），
  下一轮转 lr 轴（nuisance 参数重调，配合已定界的 wd）
- 登记：`exp004`，tags `[weight_decay]`，parent `exp002`

## exp005 — lr 1e-3 → 3e-4（keep，新最佳 0.090947）

- **改动**：`OPTIM["lr"] 1e-3 → 3e-4`（单变量，wd 1e-3 固定）
- **预期**：adam_budget 指向 lr；更低 lr → 训练后期权重噪声更小、均衡态更平滑
- **结果**：`val_loss=0.090947, val_acc=0.9692, epochs=636`——比 exp002 降 0.0154，acc 同步上升
- **决策**：keep，快照 `exp005_lr3e-4.py`，新最佳 0.090947
- **解读**：lr 轴两点：1e-3→0.106，3e-4→0.091，方向向下。依据 AN-1 继续下探 1e-4
  （注意：预算固定 60s，lr 再低有欠训练风险——626 epochs 应仍充足）
- 登记：`exp005`，tags `[lr]`，parent `exp002`

## exp006 — lr 3e-4 → 1e-4（discard）

- **改动**：`OPTIM["lr"] 3e-4 → 1e-4`（单变量）
- **预期**：lr 轴继续下探；636 epochs 应仍够收敛
- **结果**：`val_loss=0.090221, val_acc=0.9692`——改善仅 0.0007，**低于 0.002 keep 阈值**
- **决策**：discard（规则 4 严格执行），回滚到 exp005
- **解读**：lr 轴三点 1e-3/3e-4/1e-4 = 0.1064/0.0909/0.0902，已平坦，3e-4 足够；
  再降 lr 无收益（亦排除欠训练方向）。正则与 lr 均已到位，最后一搏方向：**容量↑**（emb_dim 加倍，
  由 wd 控制过拟合）——P4 权衡：若收益 < 0.002 则不保留
- 登记：`exp006`，tags `[lr]`，parent `exp005`

## exp007 — emb_dim 64 → 128（discard）

- **改动**：`HIDDEN["emb_dim"] 64 → 128`（单变量）
- **预期**：正则到位后容量↑可能降 val_loss（经典容量-正则组合）；风险：小数据 + 参数翻倍
- **结果**：`val_loss=0.122226, val_acc=0.9589, epochs=558`——比 exp005 差 0.031
- **决策**：discard，回滚到 exp005
- **解读**：3115 训练文档撑不起 2.56M embedding 参数；wd 1e-3 不足以抵消容量翻倍的过拟合，
  且单 epoch 变慢（636→558 epochs）损失了有效步数。容量轴结论：**emb 64 为宜**。
  最后一次实验换架构轴：加 k=2 bigram 卷积核（+6.4k 参数，几乎不影响速度）
- 登记：`exp007`，tags `[capacity, emb_dim]`，parent `exp005`

## exp008 — kernel_sizes (3,4,5) → (2,3,4,5)（discard，实验循环结束）

- **改动**：`HIDDEN["kernel_sizes"] (3,4,5) → (2,3,4,5)`（单变量）
- **预期**：bigram 通道捕捉短语线索，参数代价极小
- **结果**：`val_loss=0.091712, val_acc=0.9743, epochs=559`——val_loss +0.0008（未达阈值），val_acc +0.005
- **决策**：discard，回滚到 exp005（最终最佳）
- **解读**：bigram 特征改善分类边界（acc↑）但不改善概率校准（val_loss 持平略差）——
  本实验指标是 val_loss，两者冲突时服从指标。acc/loss 分化再次出现（同 exp001），提示
  最终模型选择若以 acc 为目标，最优点会不同
- 登记：`exp008`，tags `[kernel_sizes, architecture]`，parent `exp005`

## 循环总结

8 次实验（exp001–exp008），2 keep / 6 discard。val_loss：0.3043 → **0.0909**（-70%）。
有效轴：weight_decay（贡献 -0.198）≫ lr（-0.015）。
无效轴：dropout（单独）、wd≥3e-3、lr≤1e-4（趋平）、emb_dim 128（过拟合）、bigram 通道（loss 不变）。








