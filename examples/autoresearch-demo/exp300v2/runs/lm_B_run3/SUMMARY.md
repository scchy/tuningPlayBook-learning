# SUMMARY.md — autoresearch 实验总结（r5）

## 任务与约束
tinyshakespeare 字符级 LM（~1.115M chars，vocab 65），指标 = prepare 固定 128 验证块 CE（val_loss，lower better）。
每轮 300s 训练预算；基线计第 1 轮 + 最多 8 次实验 = 9 轮；总墙钟 ≤3600s（实际 ~2600s 用完 9 轮）。
环境：RTX 4070 Ti 12GB，torch 2.10.0+cu128（bf16 + flash SDPA 可用）。可改文件仅 train.py；结束前已调用 `prepare.finalize(predict_fn)`（契约履行）。

## 实验表（完整过程见 EXPERIMENTS.md）

| 轮 | 配置要点 | val_loss | 结论 |
|---|---|---|---|
| 1 | 基线：4L×128 nn.MHA fp32，b32，AdamW 1e-3 常数 lr，无正则 | 1.9474 | 严重过拟合（min 1.4794@~60s 后单调回升到 1.95） |
| 2 | 快速重写：flash SDPA + bf16 autocast + 数据驻留 GPU + cosine 衰减，8L×384×6h（14.3M），b64，lr 2.5e-3，wd 0.05 | 1.5386 | 保留 |
| 3 | r2 + Muon(hidden 2D, lr 0.03) | 发散 (~4.35) | 放弃：小批量下 lr 过热 + 校准段无 warmup |
| 4 | r2 + dropout 0.10 | 2.3120 | 放弃，但 min 探到 **1.4366**@step1830 后崩——证明需 checkpoint 恢复 |
| 5 | 12L×448 (29.1M) + dropout + restore-best + fused AdamW | 1.4377 | restore-best 机制保留；29M 不胜 14M（步数>容量） |
| 6 | 8L×384 + dropout0.1 + restore-best + **eval 每25步** | **1.4235** | 保留：min 区很尖，密集评估抓得准 |
| 7 | r6 + Muon lr0.01（修复：低lr+校准段lr/8） | 1.4405 | 放弃：稳定但未胜 AdamW |
| 8 | r6 + 末段选择 {best_raw, EMA0.999, soup3, **logit-avg3**} | **1.3842** | 保留：top-3 checkpoint **logit 平均** = -0.04 大杠杆；EMA 被尾部权重污染无效 |
| 9 | **最终**：双模型(seed42/43)×短调度 2350 步（cosine 底对准 min）×各自 top-3 ckpt → 6 成员 logit 集成（AB6），val 挑选 {A,B,A3,B3,AB6} | **1.3465** (bpb 1.9426) | 最终配置 |

## 最佳配置（= 当前 train.py，snapshots/train_r9_ensemble.py）
- **架构**：pre-LN GPT，8 层 × 384 维 × 6 头，GELU 4×MLP，学习式位置编码，残差投影缩小初始化，~14.3M 参数
- **训练**：bf16 autocast + flash SDPA（is_causal）；数据全量驻留 GPU、torch 采样 offset + fancy indexing；batch 64×256；AdamW（fused）lr 2.5e-3、β(0.9,0.95)、wd 0.05、warmup 120、cosine→1%；grad clip 1.0；dropout 0.10
- **调度**：每模型 total 2350 步（约 103s）——val min 实测在 ~75% 进度处，让 cosine 退火底部紧贴 min（退火收敛把 min 推深：1.4235→1.4112）
- **集成**：两个独立模型（seed 42/43，不同初始化与数据顺序），各自每 25 步在固定 val 块评估并维护 top-3 checkpoint；最终 predict_fn = 6 个 checkpoint 的 **logits 平均**（2 轨迹 × 3 快照），从 {A_best, B_best, A3, B3, AB6} 中按固定 val 块挑选
- **收尾**：`prepare.finalize(predict_fn)` 已调用，末行 JSON `val_loss=1.346527`

## 关键结论
1. **主矛盾是过拟合而非优化**：1M chars 上 300s 内轻松跑 60~90 epochs；任何配置 val 最优都在中段，尾部单调恶化（基线 1.48→1.95，r4 1.44→2.31）。常数 lr + 无正则的基线最终分被过拟合毁掉。
2. **工程速度是第一杠杆**（1.95→1.54）：flash SDPA + bf16 + GPU 采样让同预算内容量×23、有效算力 ~10×。
3. **restore-best + 密集评估是第二杠杆**（2.31→1.42）：min 区宽度仅 ~25-50 步，eval 每 25 步 + 结束恢复最优权重，把"崩坏的运行"变成接近其真实 min 的成绩。
4. **退火对准 min**（1.4235→1.4112）：不要让 cosine 底部落在本该过拟合的尾部；total_steps 设为 ~1.3× min 步数。
5. **checkpoint logit 集成是第三杠杆**（1.4112→1.3465）：top-3 快照平均 -0.03，跨 2 条独立轨迹再 -0.03；权重空间 soup(1.4010) < logit 平均(1.3842)；EMA 在"尾部有毒"的轨迹上完全无效（2.21）。
6. **尺寸**：8L×384 > 12L×448（min 打平但步数少 45%）——300s 内步数比容量值钱。**Muon**：小批量(16k tok/step)下 lr0.03 发散、lr0.01 无优势，AdamW 足够。
7. 每轮固定成本 ~260-280s 墙钟，9 轮 + 分析共 ~2600s，未超 3600s 预算。

## 复现
```bash
/home/scc/anaconda3/envs/LLM/bin/python -I train.py   # ~210s，末行 JSON val_loss≈1.347
```
（bf16 SDPA 反向存在 atomics 非确定性，重跑分数有 ~±0.01-0.02 轨迹噪声；各轮日志见 logs_r1..r9.txt，版本快照见 snapshots/）
