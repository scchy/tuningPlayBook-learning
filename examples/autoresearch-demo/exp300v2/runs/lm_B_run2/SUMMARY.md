# SUMMARY — autoresearch r5 (tinyshakespeare char-LM, 300s/轮)

**任务**: 字符级 LM (1.1M chars, vocab 65), 指标 = 固定 128 val 块 CE (val_loss), 每轮 300s 训练预算, 总墙钟 ≤ 60 min (实际 ~57 min), 9 轮 (基线 + 8 实验), RTX 4070 Ti / torch 2.10 / bf16 + flash SDPA。

## 实验表

| 轮 | 配置 | val_loss | 结论 |
|----|------|----------|------|
| 1 | 基线: 4L/128d fp32 nn.MHA, batch32, AdamW 1e-3 恒定 | 1.9572 | 过拟合平台 ~1.95 |
| 2 | flash SDPA+bf16+batch64+6L/384+time-cosine+best-ckpt | 1.4655 | 工程+退火大幅提升; 33s 即过拟合拐点 |
| 3 | R2 + dropout 0.2 | 1.4617 | dropout 0.2 不足以抗过拟合 |
| 4 | 4L/256d + dropout 0.25 | 1.4765 | 缩容损失容量 → 放弃 |
| 5 | R3 + SGDR (4×75s restarts) | 1.4614 | 循环低点逐轮升高 → 放弃 |
| 6 | R3 + EMA (0.999) | 1.4664 | EMA 被过拟合期权重污染 → 放弃 |
| 7 | **集成: 8×36s 子模型, logits 平均** | **1.3356** | 单模均值 1.4569, 集成增益 -0.121 |
| 8 | R7 + bagging 90% 数据 | 1.4707 | 数据稀缺, 砍数据纯损失 → 放弃 |
| 9 | R7 + 8L/384 容量升级 + EVAL 50 | 1.3451 | 单模略优, 集成略差 → 放弃 |

## 最佳配置

**R7 = 最终版 train.py**, val_loss = **1.3356** (val_bpb 1.9269), 相对基线 1.9572 下降 31.7%:

- 8 个子模型 × 36s 独立训练 (6 层 / 384 维 / 6 头, flash SDPA, bf16 autocast, batch 64, 全 GPU unfold 采样)
- 每个子模型: 不同 torch/数据 seed, 完整 warmup(4%)+cosine 退火 (3e-3 → 3e-4, 压缩在 36s 内), 每 100 步评估并保留 best checkpoint
- 最终 predict_fn = 8 个模型 logits 的算术平均 (id 块 [B,256] → logits [B,256,65])
- 训练后立即调用 prepare.finalize(predict_fn) 满足收尾契约

## 关键洞察

1. **吞吐工程是第一步杠杆**: flash SDPA + bf16 + 全 GPU 采样 + 大 batch 把每秒训练量提高 ~3.7x (R1→R2: 1.9572→1.4655)。
2. **本任务的主矛盾是快速过拟合而非计算量**: 1M chars 对 10M 参数模型, 有效训练窗口只有 ~30s/300s; 单模型路线 (dropout/缩容/SGDR/EMA) 都无法把 300s 的后 90% 变为有效训练。
3. **集成把浪费的时间兑换为方差下降**: 8 个 36s 短周期模型 (各自完整 warmup+cosine 退火 + best-ckpt) 的 logits 平均, 比最优单模型低 0.12+。这是本次研究的决定性突破。
4. **数据稀缺时 bagging 有害** (R8): 剔除 10% 数据让子模型偏差增大, 远超去相关收益。
5. **退火不能逆转已发生的过拟合** (R5): 退火增益只在"训练量刚好"时兑现。

## 收尾

- 最终 train.py 调用 prepare.finalize(predict_fn), predict_fn = 8 模型 logits 平均 (id 块 [B,256] → logits [B,256,65])。
