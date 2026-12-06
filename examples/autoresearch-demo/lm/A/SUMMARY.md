# SUMMARY — tinyshakespeare 字符级 LM，60s 墙钟预算

日期：2026-12-06 · GPU：RTX 4070 Ti · torch 2.10/cu128 · 总耗时 ~20 分钟
指标：`prepare.evaluate` 固定 128 验证块平均 CE loss（越低越好）

## 成绩

| 版本 | val_loss | bpb | 步数 |
|---|---|---|---|
| 基线（4L/d128 MHA, batch32, AdamW 1e-3 恒定） | 1.4950 | 2.1569 | 6500 |
| **最终（实验 8）** | **1.3928** | **2.0094** | 4150 |

**相对基线 −0.102（−6.9%）**。同跑原始（非 EMA）权重为 1.3900。

## 实验表

| # | 改动 | val_loss | 保留 |
|---|------|----------|------|
| 1 | SDPA/GPU采样/tying/bf16/预热（纯吞吐，配置不变） | 1.8217 | ❌ bf16 有害 |
| 2 | 同 1 但 fp32+TF32 | 1.5483 | ❌（暴露过拟合，基建保留） |
| 3 | 6L/d256@b64 + dropout0.1 + cosine(3e-3) | 1.7111 | ❌ 欠训练（仅 1450 步） |
| 4 | 4L/128@b32 + dropout0.1 + cosine(1e-3) | 1.5501 | ❌ 仍差基线 → 架构问题 |
| 5 | **去掉 weight tying** | **1.4576** | ✅ 首次超基线 |
| 6 | **6L/d192@b32 + 峰值 2e-3** | **1.3972** | ✅ 容量×步数甜点 |
| 7 | dropout 0.05 + 峰值 3e-3 | 1.4155 | ❌ 回退 |
| 8 | Exp6 + EMA(0.999) 最终评估 | 1.3928 | ✅ 最佳 |

## 最佳配置（train.py 现状，快照 `snapshots/train_exp8_final.py`）

- 模型：6 层 / 6 头 / d=192，block 256，pre-LN，bias-free QKV+proj，**输出 head 不与 embedding 绑定**，dropout 0.1（attn 内 SDPA dropout + MLP 末 + embedding 后）
- 数据：ids 常驻 GPU，`torch.randint` + 高级索引采样，batch 32
- 优化：AdamW（lr 峰值 2e-3, β=(0.9,0.95), wd 0.01, grad clip 1.0），**按墙钟比例** 5% warmup + cosine 衰减到 2%
- 精度：fp32 + TF32（**禁用 bf16**）
- 结束：EMA(0.999) 影子权重做最终评估；计时前 3 步预热排除一次性 CUDA 初始化

## 结论

1. **过拟合是主要矛盾，而非算力**：1M 字符小数据集上，60s 内小模型可跑 50–90 个 epoch。基线慢反而"躲过"了过拟合；提速后必须用容量+正则换取质量。
2. **容量×步数存在甜点区**：4L/d128（10550 步，过拟合）与 6L/d256@b64（1450 步，欠训练）都差；6L/d192@b32（4200 步，~34 epoch，dropout0.1+cosine）落在甜点。
3. **weight tying 对本任务有害**（实验 5，−0.093，单项最大收益）：vocab=65、d≤192 时输入嵌入兼任输出 head 限制容量。
4. **bf16 在小模型上损伤明显**（实验 1，+0.33）：d=128/batch32 下精度损失超过吞吐收益；fp32+TF32+flash SDPA 是正确组合。
5. **按墙钟的 warmup+cosine 衰减**稳定收尾（消除恒定 LR 的末段震荡）；EMA 在 cosine 已退火到低位时收益近零（同跑 −0.003），最后一点提升主要来自运行方差（±0.007，未做多种子验证）。
6. 若有更多预算，下一步方向：8L/d192 或 6L/d224 寻容量上限、dropout 网格（0.1 附近）、qk-norm、以及 3 种子方差刻画。

## 产物

- `train.py`：最终最佳配置（即实验 8）
- `EXPERIMENTS.md`：逐实验日志
- `snapshots/`：基线与各保留版本快照（train_baseline / train_exp2_infra_fp32 / train_exp5_best / train_exp6_best / train_exp8_final）
