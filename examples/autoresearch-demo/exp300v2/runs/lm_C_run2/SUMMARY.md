# SUMMARY.md — 自主研究收尾报告

任务：tinyshakespeare 字符级 LM（~1.11M 字符，词表 65，block 256），每轮 300s 训练预算，指标 = prepare 固定 128 验证块平均 CE（val_loss，越低越好）。约束：仅可改 train.py；总轮数 ≤9；总墙钟 ≤60min；最终版必须调用 prepare.finalize(predict_fn)。
规则依据：`.claude/skills/fast-dl-training/SKILL.md` §1–§4（基线与分解计时 → 证据定位瓶颈 → 杠杆选择 → 同口径验证）；`agents/`、`tools/` 为空。
环境：RTX 4070 Ti 12GB / torch 2.10.0+cu128 / bf16 / SDPA-flash / fused AdamW（支持矩阵实验验证过）。

## 实验表（8 轮：基线 + 7 次实验，全部经 prepare.finalize 出分）

| 轮 | 配置要点 | val_loss | val_bpb | 结论 |
|---|---|---|---|---|
| R1 | 基线：4L/4H/128d，batch32，AdamW 1e-3 常量，无正则/早停 | 1.957202 | 2.8236 | 参照 |
| R2 | 工程重写：6L/8H/512d+drop0.1，GPU 常驻采样、SDPA、bf16、fused AdamW、全长余弦、best-ckpt | 1.446046 | 2.0862 | 保留 |
| R3 | 快照集成（4×73s 重启余弦+周期末快照）；448d/drop0.15 | 1.430419 | 2.0637 | 保留（快照设计证伪，best-ckpt+正则有效） |
| R4 | 独立集成：K=6 成员 ×48.7s 绝对分片，新鲜 seed/init/数据序，best-ckpt，贪心保留，logit 平均 | 1.346214 | 1.9422 | 保留（集成路线确立） |
| R5 | Muon（Newton-Schulz 正交化，隐层矩阵）替代 AdamW | 1.410178 | 2.0345 | 放弃（回退 R4 版） |
| R6 | torch.compile（单实例+reinit 复用编译图），+18% 吞吐 | 1.339159 | 1.9320 | 保留 |
| R7 | 成员多样性：dropout∈{0.10,0.15,0.20} 循环 + lr ±15% 抖动 | 1.333490 | 1.9238 | 保留 |
| R8 | K=7（slot 收紧至 ~41.7s） | 1.342604 | 1.9370 | 放弃（成员变弱 > 第 7 成员收益；回退 R7） |

**最终成绩：R7 配置，val_loss = 1.333490（val_bpb = 1.9238），较基线 1.957202 降低 31.9%。**
最终 `train.py` = `snapshots/r7_divers6.py`（字节一致，已验证含 `prepare.finalize(predict_fn)` 调用，收尾契约满足）。

## 最佳配置（最终 train.py）

- 架构：GPT，pre-LN，6 层 / 8 头 / 448d（~14.5M 参数），无 bias 线性层，GELU(tanh)，tied embedding/head，SDPA(is_causal=True, flash)
- 训练：bf16 autocast + fp32 主权重；fused AdamW（β=(0.9,0.95)，矩阵 wd=0.1，emb/LN wd=0），grad-clip 1.0；batch 64×256；数据全 GPU 常驻（int64 张量索引切片，零 H2D）
- 集成框架：K 个独立成员，绝对墙钟分片（含成员间评估开销）；每成员：新鲜 seed/初始化/数据序，warmup 5s + 余弦退火至 25% 峰值，每 200 步在固定验证块上 best-ckpt；成员级超参多样性（dropout 0.10/0.15/0.20 循环、peak lr ±15% 抖动）；贪心保留（新成员使集成 val 变差则丢弃）
- 收尾：predict_fn(xb) = 各保留成员 state_dict 依次加载后 logits 的算术平均（fp32, eager），交 prepare.finalize 评分
- torch.compile：仅编译训练前向（固定 batch 64），评估/收尾走 eager 共享参数，规避动态 shape 重编译与输出 buffer 风险

## 关键发现

1. **过拟合是首要矛盾**：0.32M tok/s × 300s ≈ 96 epoch ≫ 1M 语料的可承受容量。基线 87s 触底 1.505 后涨到 1.96；19M 单模型 51s 触底 1.446 后涨到 3.80，且深退火（lr→8e-5）救不回——一旦深度记忆化，任何 LR 都无法恢复 val。
2. **val 最小值在退火中段**（lr≈峰值的 33-50%），不在退火终点；单模型/单周期只能高效利用 ~45s。
3. **快照集成（cyclic restart）证伪**：后续周期从记忆化状态重启，快照质量单调劣化（1.64→1.96→2.20→2.34）。
4. **独立成员集成是正解**：新鲜初始化的成员各自在浅记忆点触底（~1.42-1.44），logit 平均单调改善：6 成员 1.346，+多样性 1.333。集成增益（~0.09）远大于任何单模型调参收益。
5. **Muon 在本设置失败**：成员差 ~0.045 且吞吐 −20%（Newton-Schulz 开销）——小模型短程训练下正交化收益不抵成本。
6. **compile 温和正收益**：+18% 吞吐 → 成员步数 +13%；成员极小值前移（35s），K 与 slot 长度需与之联动。
7. 工程细节（fast-dl-training §2/§3）：GPU 常驻数据采样消除每步 H2D；损失单点同步+稀疏日志；fused 优化器带显式回退；评估与 finalize 走 fp32 eager 同口径。

## 结论

在"小语料 × 固定墙钟"约束下，最优策略不是训一个更大的模型，而是**用独立短程成员填满时间预算、以集成平均对冲单模型过拟合**。最终 val_loss ≈ 1.333（bpb ≈ 1.924），较基线 1.957 降低 32%。若继续：成员内 mini-SWA/EMA、宽度异构成员、val 上轻量 stacking 权重是下一步候选。

## 工件

- 最终版：`train.py`（=R7 或 R8 胜者，收尾前已验证调用 prepare.finalize）
- 各轮快照：`snapshots/r1_baseline.py` … `r8_k7.py`
- 台账：`EXPERIMENTS.md`；运行日志：`r*_*.log`；中间变体：`train_v*.py`（过程工件）
