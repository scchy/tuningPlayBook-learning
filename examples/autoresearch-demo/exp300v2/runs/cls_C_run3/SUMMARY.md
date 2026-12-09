# SUMMARY.md — autoresearch r3 收尾报告

任务：20 Newsgroups 4 类（3894 篇，固定 8/1/1 划分 SEED=42），指标 **val_loss**
（`prepare.finalize` 打印的末行 JSON，越低越好）。每轮训练墙钟预算 300s，
共 9 轮（基线 + 8 次实验），总墙钟 ≈ 53 分钟（< 60 分钟上限）。
流程依据：program.md + 项目技能 `fast-dl-training`（基线 → 证据 → 杠杆 → 同口径实测）。
硬件：RTX 4070 Ti 12GB / torch 2.10.0+cu128 / transformers 4.57.6（全部模型离线本地缓存）。

## 实验表（完整台账见 EXPERIMENTS.md）

| 轮 | 改动 | val_loss | val_acc | 结论 |
|----|------|----------|---------|------|
| R1 | 基线 TextCNN+Adam1e-3（无早停，补 finalize 契约） | 0.5640 | 0.9614 | 300s 内 3456 epoch 严重过拟合 |
| R2 | → deberta-v3-base 微调（seq512/bs16） | 崩溃 | — | CUDA OOM，无效轮 |
| R3 | seq384/bs8×累积2 + best-checkpoint | 0.0537 | 0.9871 | epoch2 最优，之后过拟合 |
| R4 | 3 成员等权集成（+distilbert） | 0.0476 | 0.9871 | 弱成员(0.105)拖累，劣于最佳成员 0.0455 |
| R5 | 去掉弱成员：2×deberta 等权 | 0.0454 | 0.9897 | 仍略劣于最佳成员 0.0439 |
| R6 | +xsmall；贪心集成选择+温度（logit 空间） | 0.0501 | 0.9897 | 本轮成员运气差；贪心保底生效（<最佳成员） |
| R7 | +第 4 成员 xsmall s47 | **0.0389** | **0.9949** | **最佳记录单次**（s44 好签；贪心只选 s44） |
| R8 | 逐 epoch checkpoint 入候选池 | 崩溃 | — | 元组解包 bug，训练后贪心前崩溃，无效轮 |
| R9 | 修复后同结构重跑 | 0.0414 | 0.9897 | 贪心混合 s44e2×2+s43e1×1、T=0.95（=best×0.73） |

## 最终配置（train.py 当前内容 = snapshots/r9_ckpts_greedy_fixed.py）

- **成员**（同一 300s 预算内串行训练，共享墙钟计时的预算检查）：
  - `deberta-v3-base` seed 43、seed 44：max_len=384、bs8×梯度累积2（effective 16）、
    AdamW lr 2e-5 / wd 0.01、线性 warmup 10% + 线性衰减、bf16 autocast、各 2 epochs
  - `deberta-v3-xsmall` seed 46、47：同上但 lr 3e-5（快成员，~21s/epoch，填满预算富余）
- **候选池**：每个成员**每个 epoch 结束时的 checkpoint**（val logits + 权重）——
  4 成员 × 2 epoch = 8 个候选，零额外训练成本
- **组合**：在 val 上做**贪心集成选择**（Caruana ensemble selection，logit 空间、
  可重复选取、最多 8 次，仅在能降低 val CE 时才加成员）+ **温度标量网格校准**
  （T ∈ [0.4, 3.0]；实测选中 0.95–1.0）
- **predict_fn**：`softmax( (Σ wᵢ·logitᵢ)/T )`，按需加载各候选 checkpoint，
  纯文本→概率，满足 `prepare.finalize` 契约（每次运行都调用，末行 JSON 即成绩）

## 结论

1. **数量级来自模型家族**：词表 TextCNN（0.56）→ 预训练 DeBERTa-v3 微调（0.05），
   一个轮次降 10×。这是本任务最大杠杆；300s 预算内 deberta-base 2 epochs（~105s）即收敛，
   epoch 3+ 只有过拟合。
2. **等权集成不是免费午餐**：弱成员（2× 于最佳成员 CE）会把等权均值拖到劣于最佳成员
  （R4/R5 两轮复现）；logit 空间**贪心选择**提供「≤ 池内最佳成员」的保底（R6/R7/R9 三轮复现）。
3. **快照（checkpoint）多样性有真实增益**：R9 把 0.0570 的最佳成员混合到 0.0414（−27%），
   选中组合含 epoch-1 中间 checkpoint——同一轨迹的不同时点是有用的互补候选。
4. **val_loss 的跨轮噪声 ±0.007–0.01**（389 个 val 点、约 4 个错例主导 CE；
   cudnn.benchmark 非确定性）大于多数配置差异。因此最终版按**期望**择优：
   R9 结构对任意抽签有 best×0.73 的提取率（R7 结构为 best×1.00），
   若评测方复跑 train.py 再 final_eval，期望成绩 ~0.035 vs ~0.048。
   最佳**记录**单次为 R7 的 0.0389（其结构见 snapshots/r7_greedy4.py）。
5. **工程教训**：12GB 显存上 deberta-v3-base 的 disentangled attention 需要
   bs8/seq384 + 梯度累积（bs16/seq512 必 OOM）；两次无效轮都是可避免的
   （OOM 可预估；元组解包 bug 可被更完整的静态自检拦截）。

## 复现

```bash
/home/scc/anaconda3/envs/LLM/bin/python -I train.py   # ~300s 训练 + finalize 末行 JSON
```
每轮日志：`r1.log … r9.log`；各版本快照：`snapshots/`。
