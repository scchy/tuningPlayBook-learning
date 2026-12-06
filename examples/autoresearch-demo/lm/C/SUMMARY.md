# SUMMARY — tinyshakespeare 字符级 LM，60s 墙钟预算

任务：`/home/scc/anaconda3/envs/LLM/bin/python -I train.py`（60s 训练预算），
指标 = `prepare.evaluate` 固定验证块平均 CE loss（越低越好）。
硬件：RTX 4070 Ti，torch 2.10+cu128。基线 + 8 次实验，全程约 15 分钟。

## 实验表

| # | 配置要点 | val_loss | 保留? |
|---|----------|----------|-------|
| 0 | 基线：4L/4H/128d，batch 32，`nn.MultiheadAttention`+显式 mask，lr 1e-3 恒定，每 25 步评估 | 1.5006 | — |
| 1 | 吞吐工程：SDPA 因果注意力、GPU 常驻数据+GPU 采样、tf32、仅 2 次中期评估、batch 64 | 1.5057 | ✗（吞吐 ×1.6 但 loss 未降） |
| 2 | =1 + warmup+余弦，peak **3e-3** | 1.6430 | ✗ 发散 |
| 3 | =2 但 peak **1.5e-3** | 1.4882 | ✓ |
| 4 | =3 + 模型放大 **6L/256d/8H**（~4.7M 参数） | **1.4647** | ✓ **最佳** |
| 5 | =4 + bf16 autocast | 2.1612 | ✗ 中途发散 |
| 6 | =4 改 8L（~6.3M 参数） | 1.4737 | ✗ 欠训练 |
| 7 | =4 + weight tying + GPT-2 初始化 | 1.5254 | ✗ 初始化偏慢热 |
| 8 | =4 + peak 2e-3、余弦下限 0.05× | 1.4774 | ✗ lr 偏热 |

**最佳：Exp4，val_loss = 1.4647（bpb 2.1132）**，1500 步 / 24.6M token / 59.4s。

## 最终配置（train.py，已恢复为 Exp4 版本）

- 模型：GPT，6 层 × 256 维 × 8 头（~4.7M 参数），block 256，PyTorch 默认初始化，无 dropout
- 注意力：`F.scaled_dot_product_attention(is_causal=True)`（flash 路径），QKV/proj 无 bias
- 数据：全量 ids 常驻 GPU，`torch.randint` GPU 侧采样，一次高级索引得 (B, 257) 切 x/y，无 H2D 拷贝
- 优化：AdamW lr 1.5e-3（2s 线性 warmup → 时间基余弦退火至 0.1×@58s），wd 0.01，β=(0.9, 0.95)，grad clip 1.0，batch 64
- 评估：仅在 ~25s / ~50s / 结束时各调一次 `prepare.evaluate`（省下基线中 ~260 次评估的开销）

## 结论

1. **工程提速是前提但不是得分点**：SDPA + GPU 采样 + 少评估把吞吐提到 ~1.6×（88M token/60s），
   但没有 lr 调度时 loss 反而略差（更新次数变少、恒定 lr 末端噪声大）。
2. **时间基 warmup+余弦调度是最大正收益之一**（1.5057→1.4882），且对 peak lr 极敏感：
   3e-3 直接发散、2e-3 末端变差、1.5e-3 恰好（batch 64 / 6L×256d 下）。
3. **60s 预算下容量/token 权衡的甜点在 ~4.7M 参数**：4L×128d(88M tok) 1.4882 <
   6L×256d(24.6M tok) **1.4647** > 8L(18.7M tok) 1.4737——继续加深会欠训练。
4. **两个反直觉的失败**：bf16 autocast 虽把步数翻倍但中途数值发散（fp32 全程稳定）；
   GPT-2 式 0.02 初始化在 256d/1500 步的小模型短程训练中比 PyTorch 默认初始化差。
5. 净改善：**1.5006 → 1.4647（−0.036，−2.4%）**。

失败实验（2/5/6/7/8）均已把 train.py 回退；`snapshots/` 保留了各版本源码，`expN_run.log` 为各次运行完整输出。
