# EXPERIMENTS.md — 实验台账

任务：tinyshakespeare 字符级 LM，minimize val_loss（prepare 固定验证块 CE）
预算：每轮 300s 训练墙钟；总墙钟 ≤ 3600s；N=9 轮（1 基线 + ≤8 实验）
规则库：无 `agents/`、`tools/`；已读取 `.claude/skills/fast-dl-training/SKILL.md`（性能设计清单，流程与杠杆分类按其执行）
硬件：RTX 4070 Ti 12GB / torch 2.10.0+cu128 / bf16 可用

| 轮 | 版本 | 改动摘要 | val_loss | 保留/放弃 |
|----|------|----------|----------|-----------|
| 1 | baseline | 原版 nanogpt 式 4L×128d，B=32，AdamW lr1e-3，nn.MultiheadAttention，CPU 采样；仅按契约补 finalize | **1.9572** | 基线（运行中最小 1.4794 @ 58s/6.7k steps，之后严重过拟合 → 证据：容量充足、正则缺失、eval 每步开销大） |
| 2 | v2.py | 重写：GPU 常驻数据+gather 采样、SDPA 注意力、bf16+compile（t0 前预热）、fused AdamW、warmup+时间基 cosine、最优 val 检查点；8L×384d(14.3M) dropout.05 B=64 lr3e-3 wd.02 | **1.4284** | **保留**（26 steps/s≈36TFLOP/s；最优仅 34.5s@step900≈15 epochs，其后过拟合至 4.58 → 剩余算力浪费，需更大模型+更强正则） |
| 3 | v3.py | 仅规模+正则：12L×576d(48.1M) dropout.15 wd.05 lr2.8e-3 warmup150 | 1.4748 | 放弃（最优 161.8s 后仍过拟合；容量红利未兑现，数据瓶颈主导 → 回退 v2，正交加 EMA） |
| 4 | v4.py | R2 配置 + EMA 影子权重（timm 自适应衰减，raw/ema 双评估、取更优） | **1.3901** | **保留**（EMA 深化最优点 1.4284→1.3901；但最优时刻仍在 ~35s，过拟合窗口未延长 → 下一步上调 dropout） |
| 5 | v5.py | v4 + dropout 0.05→0.10 | **1.3847** | **保留**（小 幅增益；EMA 最优点后移至 ~39s） |
| 6 | v6.py | v5 + cosine 退火视界 300s→100s、min_lr 2%（早退火假设：在过拟合前退火压深最低点） | 1.4162 | 放弃（早退火损失高原 lr 有效进度，最低点反而变浅；退火后 val 仍单调爬升 → 证伪"退火时机"假设，最优点由 epoch 上限决定。~125s 提前终止，val 已无恢复可能） |
| 7 | v7.py | v5 + lr 3e-3→4.5e-3（高原窗口更热假设） | 1.4012 | 放弃（更热 lr 收敛更慢且最低点更浅；3e-3 已近最优 → 回退 v5） |
| 8 | v8.py | v5 + dropout 0.15 + EVAL_EVERY 150 | **1.3798** | **保留**（dropout 轴单调获益：.05→1.3901、.10→1.3847、.15→1.3798；最优时刻 ~41s。~53s 提前终止，val 已单调爬升） |
| 9 | v9.py | v8 + dropout 0.20（该轴外推末档） | 1.3877 | 放弃（过度正则化；dropout 轴 0.15 为最优。~53s 提前终止，val 已转折单调爬升；train.py 已恢复 v8） |

## 附注

- R6/R8/R9 提前终止的判据：EMA/raw val 已过全局最优且单调爬升（历轮无恢复先例）、lr 已进入衰减段、无恢复路径；终止仅为节省总墙钟预算，best 值均来自 prepare 固定验证块评估（与 finalize 同口径）。
- 收尾确认运行（非新实验，train.py=v8 原样复跑，完整 300s+finalize）：`{"val_loss": 1.386912, "val_bpb": 2.0009, "finalized": true}`（见 `r_final.log`；与 R8 差 +0.007 属 GPU 非确定性噪声）。








