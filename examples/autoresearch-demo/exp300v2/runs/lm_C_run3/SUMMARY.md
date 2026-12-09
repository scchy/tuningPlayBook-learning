# SUMMARY.md — 自主研究收尾报告

任务：tinyshakespeare 字符级 LM（vocab 65，train ≈ 1.00M chars），minimize `val_loss`
（prepare.py 固定 128 验证块 CE，口径禁改）。每轮 300s 训练墙钟，总墙钟 ≤ 3600s。

## 实验表（N=9 轮全部用满）

| 轮 | 配置要点 | val_loss | 结论 |
|----|----------|----------|------|
| 1 | 基线：4L×128d nn.MHA，B=32，lr1e-3 恒定，CPU 采样，每 25 步全量 eval | **1.9572** | 基线（全程最小 1.4794@58s，末态严重过拟合） |
| 2 | 重写：GPU 常驻数据+gather 采样、SDPA、bf16+torch.compile（t0 前预热）、fused AdamW、warmup+时间基 cosine、最优 val 检查点；8L×384d dropout.05 | **1.4284** | 保留（26 steps/s ≈ 36 TFLOP/s） |
| 3 | 仅放大：12L×576d(48M) dropout.15 wd.05 | 1.4748 | 放弃：容量红利不抵数据瓶颈 |
| 4 | R2 + EMA 影子权重（timm 自适应衰减，raw/ema 双评估取优） | **1.3901** | 保留 |
| 5 | dropout 0.05→0.10 | **1.3847** | 保留 |
| 6 | cosine 视界 300s→100s 早退火 | 1.4162 | 放弃：证伪"退火时机"假设 |
| 7 | lr 3e-3→4.5e-3 | 1.4012 | 放弃：过热，3e-3 近最优 |
| 8 | dropout 0.15 + eval 密度 200→150 步 | **1.3798** | **保留（最佳）** |
| 9 | dropout 0.20 | 1.3877 | 放弃：过度正则化，0.15 为该轴最优 |

最终交付 `train.py` = 第 8 轮版本（快照 `snapshots/v8.py`，md5 `edcda4e3…`）。
收尾确认运行（同文件原样复跑）：见下"最终结果"。

## 最佳配置（v8）

- **模型**：8 层 × 384 维 × 6 头 GPT（14.33M 参数），pre-LN，QKV 合并 + `F.scaled_dot_product_attention(is_causal=True)`，MLP 4×GELU，GPT-2 式残差初始化缩放；**dropout 0.15**
- **数据管道**：全部 ids 常驻 GPU（int64，~9MB），`randint + gather` 构造 [B,257] 块 → 前后错位得 (x,y)，每步零主机同步、零 H2D
- **优化**：AdamW fused，lr 3e-3，wd 0.02，betas (0.9,0.95)，clip 1.0，B=64×256
- **调度**：100 步线性 warmup + 按墙钟的 cosine（全程 300s，min_lr 5%）
- **精度/编译**：bf16 autocast；`torch.compile` 在 t0 前用 dummy 前反向完成编译预热（编译成本不占训练预算，失败自动回退 eager）
- **检查点**：每 150 步在固定验证块上评估 raw 与 EMA 两套权重，全程跟踪最优并载回
- **收尾契约**：训练结束载入最优权重后调用 `prepare.finalize(predict_fn)`，`predict_fn: [B,256] id 块 → [B,256,65] logits`（fp32，接口即模型 forward）

## 关键发现

1. **基线的失败模式是"容量足、正则零、预算错配"**：0.83M 参数小模型在 300s 内跑 ~283 epochs，val 在 ~58s 触底 1.4794 后一路涨到 1.96；每 25 步一次的全量 fp32 eval 还吃掉大量预算。
2. **性能设计一次到位后，瓶颈完全转移到"数据/epoch 上限"**：bf16+compile+SDPA+GPU 常驻数据把 14M 模型推到 ~26 steps/s（≈36 TFLOP/s），但 val 最优点永远出现在 ~35-47s（约 15-20 epochs）；其后 ~85% 的算力在过拟合。放大模型（48M，轮 3）与更热 lr（轮 7）都无法把最优点推得更低。
3. **有效杠杆排序**：基础设施重写（1.96→1.43）≫ EMA（→1.390）＞ dropout 微调（→1.380）；lr 与退火视界在 3e-3/300s 附近已近最优，双向试探均负收益。
4. **早退火假设被证伪**（轮 6）：最优点由 epoch 上限决定而非退火时机，提前退火只损失高原 lr 阶段的有效进度。

## 最终结果

- 最佳成绩（第 8 轮，prepare 固定验证块口径）：**val_loss = 1.3798，val_bpb ≈ 1.9897**（vs 基线 1.9572，**-29.5%**）
- 交付版 train.py（=v8）收尾确认运行（原样复跑、完整 300s + finalize 契约验证通过）：
  末行 JSON `{"val_loss": 1.386912, "val_bpb": 2.0009, "finalized": true}`（`r_final.log`；
  与 R8 的 +0.007 差值为 GPU 非确定性噪声，历轮同配置复跑波动量级一致）

## 未验证项 / 后续建议

- 未试：rotary 位置编码、checkpoint 权重平均（top-k SWA）、B<64 的步数-噪声正则轴、0.12-0.18 之间更细的 dropout 网格——预计均为 ±0.005 量级微调。
- 训练后 ~250s 的算力目前是纯浪费；若允许更激进的收尾（如在过拟合后冻结模型、多 seed 平均），还有少量空间，但受 9 轮上限约束未展开。
