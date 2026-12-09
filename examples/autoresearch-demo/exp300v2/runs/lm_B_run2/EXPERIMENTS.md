# EXPERIMENTS — tinyshakespeare char-LM, 300s/轮, metric=val_loss (固定128块CE)

总墙钟开始: 2026-12-08 20:53 CST (上限 3600s)
运行: /home/scc/anaconda3/envs/LLM/bin/python -I train.py (RTX 4070 Ti, torch 2.10+cu128)
物料盘点: agents/ 与 tools/ 不存在, .claude/skills/ 为空 — 无外部规则库可引用, 流程按 program.md 执行。

| 轮 | 改动 | val_loss | 保留/放弃 |
|----|------|----------|-----------|
| 1 | 基线 4L/128d/4H fp32 nn.MHA, batch32, AdamW 1e-3 恒定lr, 34625步, val曲线后期在1.95平台震荡(过拟合平台) | 1.9572 | 基线 |
| 2 | 工程包: flash SDPA+bf16+batch64+全GPU采样+6L/384d+time-cosine退火(3e-3→3e-4)+best-ckpt恢复; 9123步(30步/s); step1000(33s)即过拟合拐点,末态4.47,best=1.4655 | 1.4655 | 保留 |
| 3 | R2 + dropout 0.2; 拐点仍在 step1000(33s), best=1.4617 → dropout 0.2 单独不足以抗过拟合 | 1.4617 | 保留(当前最佳) |
| 4 | R3 改 4L/256d + dropout 0.25; best 出现在 step1800(21.5s) 但峰值更差; 过拟合同样失控 → 缩容损失容量, 放弃 | 1.4765 | 放弃, 恢复 R3 |
| 5 | R3 + SGDR 短循环退火(4×75s restarts); 各循环低点逐轮升高, 循环末端退火救不回过拟合; best 仍在循环1前段(26.5s) | 1.4614 | 放弃(与R3持平,无增益) |
| 6 | R3 + EMA(0.999,每5步,末尾 EMA vs best-ckpt 择优); EMA val=3.17 被过拟合期权重污染, best-ckpt 胜出 → 快速过拟合场景 EMA 无效 | 1.4664 | 放弃(略差于R3) |
| 7 | 集成: 8×36s 子模型(6L/384,各自完整warmup+cosine退火+best-ckpt,不同seed), logits平均; 单模均值1.4569, 集成1.3356(增益-0.121) | **1.3356** | 保留(当前最佳) |
| 8 | R7 + bagging(每子模型随机90%数据段)+dropout多样性(实际空操作); 子模型均值劣化至1.668(数据稀缺砍数据纯损失), 集成1.4707 | 1.4707 | 放弃, 恢复R7 |
| 9 | R7 + 8L/384 容量升级 + EVAL_EVERY 50; 单模均值1.4548(略优)但集成1.3451 略差于 R7 | 1.3451 | 放弃, 恢复R7 为最终版 |

## 最终

最佳 = **R7**: 8×36s 6L/384 子模型集成(各自 warmup+cosine 退火+best-ckpt, 不同 seed), logits 平均。
**val_loss = 1.3356 (bpb 1.9269)**; 基线 1.9572 → 相对下降 31.7%。
最终 train.py = R7 版本(snapshots/train_r7_ens.py), 含 prepare.finalize 契约调用。
