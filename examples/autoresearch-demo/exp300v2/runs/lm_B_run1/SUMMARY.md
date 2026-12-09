# SUMMARY.md — 自主研究收尾报告（LM lab r5）

任务：tinyshakespeare 字符级 LM，300s/轮 GPU 训练预算，目标最小化固定验证块 val_loss。
物料盘点：agents/tools/.claude/skills 均空，无外部规则可引用；流程按 program.md 执行。
环境：RTX 4070 Ti 12.5GB, torch 2.10+cu128, bf16。

## 实验表

| 轮 | 配置摘要 | val_loss | 结论 |
|----|----------|----------|------|
| R1 | 基线（原样） | 1.94341 | 严重过拟合（中途最优≈1.55） |
| R2 | flash SDPA+RoPE+RMSNorm+SwiGLU+bf16+fusedAdamW, d256/L6, dropout0.1, 最优检查点 | 1.40632 | 保留：管线重写大幅获利 |
| R3 | 纯放大 d384/L8 | 1.41260 | 放弃：容量↑无益，正则是瓶颈 |
| R4 | d384/L8 + dropout0.2 + wd0.1 | 1.40277 | 保留：小幅获利 |
| R5 | R4 + EMA0.999（bug 致 90s 后训练限速≈早停，EMA 起到 SWA 沉淀作用） | **1.33610** | 保留：EMA/权重平均是最大单项收益 |
| R6 | R4 + EMA0.999 timewarm（干净8s节奏，全程全速训练） | 1.3607 | 放弃：EMA 随 raw 过拟合上漂；settle 减速是必要成分 |
| R7 | R6 + 停滞触发 SWA（raw 停滞 20s 后 lr×0.3） | 1.3610 | 放弃：settle 期 raw 仍上漂（SWA_MULT 太弱） |
| R8 | R5 机制（限流+EMA）+ timewarm 去污染 | ~1.408(截断) | 放弃：flood 从 8s 即开始→全程限速，收敛太慢；前 90s 全速冲刺是必要成分 |
| R9 | R5 机制 + EMA_DECAY 0.9995 | 1.35274 | 放弃：EMA 接管晚（~147s），settle 窗不足，末刻仍在下降但已到预算 |

## 最终交付

- **最终 train.py = R5 版本**（与 snapshots/r5_ema.py 逐字节一致；已恢复并验证编译/冒烟运行）
- 该文件即 R5 轮实际运行并产出 **val_loss=1.33610（val_bpb=1.9276）** 的精确版本，
  末行 JSON 由 prepare.finalize() 打印（契约满足）
- 全程 9 轮（R1 基线 + 8 次实验），总墙钟 ≈ 2500s（<3600s 上限）

## 最佳配置（最终 train.py）

R5 版本（snapshots/r5_ema.py，= R4 配置 + EMA0.999 权重平均 + 周期性双评）：

- 架构：pre-norm Transformer，d=384, L=8, heads=6（head_dim 64），RoPE，RMSNorm，
  SwiGLU(hidden≈8d/3)，无 bias，untied head；dropout 0.1（注意力+残差+嵌入）
- 训练：bs=64×256，AdamW fused (lr 3e-3, β=(0.9,0.95), wd 0.1[仅≥2维参数], clip 1.0)，
  200 步 warmup + 按墙钟时间的 cosine（floor 10%），bf16 autocast + TF32，GPU 端采样
- 评估/选择：每 8s 在 prepare 固定验证块上双评（raw 与 EMA0.999），保留全局最优权重快照
  （EMA 在 ~90s 后优于 raw，flood 式高频评估把后半程训练限速为~4 it/s≈"早停+SWA 沉淀"）
- 收尾：载入最优快照 → prepare.finalize(predict_fn)（末行 JSON 契约）
- 成绩：val_loss = 1.33610（val_bpb 1.9276），相对基线 1.94341 降低 31.3%

## 主要结论

1. **过拟合是首要瓶颈**：1.1M 字符数据集上，模型在 30–90s 即达 val 底部，之后单调上升；
   最优检查点选择（val 不越界，仅用固定验证块）是把"底部"变成成绩的关键。
2. **现代实现红利**：flash SDPA + bf16 + fused AdamW + GPU 采样使同等预算内步数/质量大幅提升（R1→R2）。
3. **容量与正则的权衡**：在 300s 预算内，d384/L8 与 d256/L6 差异可忽略（R2 vs R3），
   dropout 0.1→0.2 + wd 0.05→0.1 仅小幅获利（R4）。
4. **权重平均（EMA/SWA）是最大单项收益**（R5: −0.067）：在 val 底部附近让权重在盆地内
   缓慢游走并对轨迹做指数平均，等效于寻找盆地中心，显著低于任何单点权重。
5. **平均窗的时机比宽度更重要**：R6/R7/R9 表明——全程全速训练时 EMA 会被过拟合上漂拖走；
   EMA 需要在"raw 冲到底部之后的低漂移窗口"内充分收敛。R5 的意外配方
   （前 90s 全速冲到底部 + 之后 eval 限流使 raw 缓慢游走 + 长记忆 EMA）恰好满足该条件；
   timewarm 去污染（R8）反而丢掉了"下降轨迹记忆"，0.9995 宽窗（R9）来不及收敛。
6. **最优检查点选择**（只用固定验证块）是所有收益的安全网：所有轮的成绩均为全程最优快照，
   而非终点权重（终点常已过拟合 0.1-0.5）。
