# SUMMARY.md — autoresearch r4 最终报告

任务：tinyshakespeare 字符级 LM（1.11M char，vocab 65），**300s 墙钟训练预算**，指标 = prepare 固定
128 验证块 CE（val_loss，**预算末值口径**、无 best-checkpoint 选择机制，EN-6 自 R1 贯穿）。
硬件 RTX 4070 Ti / torch 2.10 cu128。协议：agents/tuning-protocol.yaml（规则 ID 引用见台账）。

## 实验表（9 轮预算用 8 轮；完整曲线与诊断见 EXPERIMENTS.md）

| 轮 | 配置要点 | val_loss | bpb | 判定 |
|---|---|---|---|---|
| R1 | 基线 4L/128 nn.MHA fp32 AdamW 1e-3 const b32 | 1.9474 | 2.8094 | 基线 |
| R2 | SDPA+bf16+fusedAdamW + dropout0.1 + warmup/cosine 峰值2e-3 | 1.5300 | 2.2073 | ✅ |
| R3 | 规模 8L/6H/384（14M 参数）drop0.15 b64 lr3e-3 | 3.4160 | 4.9282 | ❌ |
| R4 | R3 + dropout 0.25 | 2.3981 | 3.4597 | ❌ |
| R5 | R4 + EMA(60s)+batch256+lr6e-3+wd0.1 | 1.8518 | 2.6716 | ❌ |
| R6 | R5 + cosine 50% 预算退火至 0.5% 峰值后冻结 | 1.4574 | 2.1026 | ✅ |
| R7 | R6 + 退火终点前移至 35%（105s≈raw 底） | **1.4176** | 2.0452 | ✅✅ 最终 |
| R8 | 时间分片双成员集成（warmup 漂移 bug） | 1.4304 | 2.0637 | ❌ |
| R9 | 修正配方后的双成员集成 | 1.4293 | 2.0621 | ❌（回滚R7） |

**最终成绩：val_loss = 1.4176（val_bpb 2.0452），基线 1.9474 → Δ −0.5298（−27.2%）。9/9 轮用尽。**

## 关键发现

1. **瓶颈是泛化/数据，不是算力**（R1-R3，curve_diag 模式1）：115-270 st/s 吞吐下 300s =
   100-600 epoch 曝露，一切静态配置都在中途见底后过拟合上升，预算末值口径受罚极重
   （R3：best 1.4409 → 末值 3.42）。
2. **容量压低可达下界但加速过拟合**：8L/384 best 1.44 < 4L/128 best 1.46，但见底 12 epoch vs
   300 epoch（param-epochs 近似守恒）；可用计算 ≈ 未正则最优所需 ~7.6×。
3. **静态正则拉伸不足**：dropout 0.1→0.25 只把过拟合点拉伸 ~4×；batch256/wd0.1 减 Adam 步数
   有辅助作用，但 raw 权重仍持续记忆（Adam 步长∝lr，后期小 lr 也无法幸免）。
4. **EMA（Polyak）是数据受限域核心杠杆**（AD-6）：R5 best_ema 1.4001（全程最低单点）。
5. **退火-冻结调度是终点落地的关键**（AN-4 延伸）：cosine 在 raw 底部（≈35% 预算）完成退火至
   0.5% 峰值并冻结 → raw 定格于 1.4210、EMA 收敛 1.4176。退火过晚（R6, 50%）浪费在中 lr 记忆上。
6. **吞吐栈**（AD-4）：MHA/fp32 → SDPA/bf16/fused = 2.34× 步速；batch 256 与 64 的 tok/s 持平
   （365K→320K）但同 token 下 Adam 步数 3.7×↓。

## 最佳配置（= 最终 train.py，已恢复为 R7 版并通过 py_compile 验证）

- 模型：8L / 6H / d384 GPT（pre-LN，GELU 4×MLP），dropout 0.25（emb+每块残差后），~14M 参数
- 训练：AdamW fused（betas 0.9/0.95，wd 0.1，clip 1.0），batch 256×256 tokens，bf16 autocast
- 调度：warmup 3%（9s）→ cosine 至 0.5% 峰值（6e-3）于 **35% 预算（105s）**完成并保持冻结
- 收尾：EMA（tau=60s，时间基）权重 → prepare.finalize（v2.1 契约）

## 结论与后续方向

- 墙钟预算 + 预算末值口径下，正确形态 = **容量适中 + 强正则 + EMA + 退火恰在 raw 底部完成并冻结**；
  「训练更久」在此域是伪目标，终点落点质量才是。
- R8/R9 教训：时间分片集成需严格复用最佳单成员配方；且单种子方差（AD-1 未刻画）~0.015 量级，
  小于该量级的改进不具备采纳资格——本实验 9 轮均单种子，结论强度以此为限。
- 未竟方向：anneal_end_frac 0.30-0.40 微调、4L/256+EMA 容量-正则再平衡、torch.compile 换取
  更大有效 batch、多种子方差刻画后重标定集成增益。
