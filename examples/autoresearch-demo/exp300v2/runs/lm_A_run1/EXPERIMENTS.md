# EXPERIMENTS.md — 实验台账（autoresearch r4）

口径（贯穿全程，EN-6）：val_loss = prepare 固定 128 验证块 CE（nat/token），**预算末值**口径
（不启用 best-checkpoint 回溯选择；best-seen 仅作诊断双数披露）。每轮 300s 训练预算，
`python -I train.py`，seed=42。总轮数 N=9（R1 基线 + 最多 8 次实验），总墙钟 60min。

| 轮 | 改动（单一目标） | val_loss | bpb | steps | 判定 | 规则依据 |
|---|---|---|---|---|---|---|
| R1 | 基线：4L/4H/d128 GPT（nn.MHA, fp32, AdamW 1e-3 const, batch32）+ finalize 钩子 | **1.9474** | 2.8094 | 34575 | 基线 | SU-4 |

R1 曲线诊断（curve_diagnosis 模式1）：val 于 step~8K 见底 ~1.48 后单调上升至末值 1.9474
→ 病态过拟合（数据仅 1.0M char，34575 步 ≈ 253 epoch）。协议动作：加正则，不缩模型。
吞吐 115 st/s（fp32 MHA）。best-seen=1.4790（诊断双数披露，EN-6；口径=预算末值，贯穿全程）。

| 轮 | 改动 | val_loss | bpb | steps | 判定 | 规则依据 |
|---|---|---|---|---|---|---|
| R2 | 复合栈：SDPA+bf16+fusedAdamW（吞吐）+ dropout0.1 + 时间基 warmup2%+cosine→5%（峰值2e-3）。变量清单见 train.py 头注。回滚点=snapshots/r2.py | **1.5300** | 2.2073 | 81000 | ✅保留（−0.417） | AD-4/AD-5, curve_diag-1 |

R2 诊断：吞吐 269.5 st/s（2.34× R1）；best-seen 1.4635（step~40K），末段仍缓慢过拟合上升
（65 epoch× ~10 后即 600 epoch 曝露）→ 数据受限，小模型+高曝露仍记忆。下一步：加容量+降曝露（R3）。

| 轮 | 改动 | val_loss | bpb | steps | 判定 | 规则依据 |
|---|---|---|---|---|---|---|
| R3 | 规模：8L/6H/d384（~14M 参数），dropout 0.15，batch 64，lr_peak 3e-3，warmup 3%（其余同 R2） | **3.4160** | 4.9282 | 6800 | ❌放弃（回滚 R2） | AN-1 扩维, SU-1 |

R3 诊断：best-seen **1.4409**@36s（~12 epoch 见底）后爆炸式过拟合（末值 3.42）。容量↑确实压低可达 best
（1.44 < R2 best 1.46），但瓶颈=泛化。bf16 利用率 30.7 TFLOPs；param-epochs 估算：可用计算≈未正则 best
所需 ~7.6×，dropout0.1 拉伸仅 ~4.6× → 需更强正则把曲线拉伸 ~8× 使末点落地。

| 轮 | 改动 | val_loss | bpb | steps | 判定 | 规则依据 |
|---|---|---|---|---|---|---|
| R4 | 正则强度：R3 架构 dropout 0.15→0.25（单变量，scientific=dropout） | **2.3981** | 3.4597 | 6800 | ❌放弃（回滚 R2） | curve_diag-1 |

R4 诊断：best 1.4238@54s（拉伸至 ~24 epoch，R3 的 2 倍）后仍上升；末段 lr 已衰至 1.5e-4 仍过拟合至 2.40
→ 静态正则（dropout）外推不足以拉伸 ~8×。结论：需结构性手段（EMA/减步数），转 R5。

| 轮 | 改动 | val_loss | bpb | steps | 判定 | 规则依据 |
|---|---|---|---|---|---|---|
| R5 | 复合：EMA(tau=60s,时间基,末值=EMA权重) + batch 256/lr 6e-3 + wd 0.1（架构/调度/dropout0.25 同 R4） | **1.8518** | 2.6716 | 1480 | ❌数值放弃，机制保留 | AD-6, P5 |

R5 诊断：**best_ema 1.4001**@162s（历史最优单点）——EMA 交叉生效（raw 98s 见底 1.4259 后反弹，
EMA 继续降至 1.40）。但 Adam 步长∝lr，后期 lr 1e-3~3e-4 仍持续记忆，raw 末值 2.08 把 EMA 拖到 1.85。
吞吐 4.92 st/s（320K tok/s，batch256 与 64 持平）。→ R6：退火在 raw 底部附近完成并冻结。

| 轮 | 改动 | val_loss | bpb | steps | 判定 | 规则依据 |
|---|---|---|---|---|---|---|
| R6 | 调度形状：cosine 于 50% 预算退火至 0.5% 峰值后冻结保持（余同 R5，EMA tau60s） | **1.4574** | 2.1026 | 1480 | ✅保留（新最佳） | AN-4, AD-4 |

R6 诊断：机制成立——raw 底 1.4311@98s 后仅微爬（末 1.4715，vs R5 同期 1.73+），best_ema **1.4144**。
**冻结悖论**：raw 冻结值(1.47) > EMA 瞬时值(1.414) → 剩余 145s EMA 上漂 +0.043 至 1.4574。
floor lr(3e-5) 下 raw 仍缓慢爬升（Adam 步长∝lr，740 步×3e-5 位移仍可观）。→ R7 退火终点前移贴底。

| 轮 | 改动 | val_loss | bpb | steps | 判定 | 规则依据 |
|---|---|---|---|---|---|---|
| R7 | 退火终点 0.5→0.35（105s ≈ raw 底 98s；余同 R6） | **1.4176** | 2.0452 | 1480 | ✅保留（新最佳） | AN-4 |

R7 诊断：快退火减少累计记忆 → raw 底更深（1.4215 vs R6 1.4311）；raw 冻结 1.4210，
EMA 收敛 1.4176（best_ema 1.4120@~200s）。退火终点≈raw 底 = 落点最优。

| 轮 | 改动 | val_loss | bpb | steps | 判定 | 规则依据 |
|---|---|---|---|---|---|---|
| R8 | 双成员时间分片集成：A(0-110s, 退火105s, warmup6s) + B(112-300s, 退火207s, seed123)，predict=双 EMA logits 均值 | 1.4304 | 2.0637 | 1515 | ❌放弃（回滚 R7） | AD-6 |

R8 诊断：集成本身有效（ens 1.4304 < emaA 1.4574，Δ−0.027），但 A 成员质量意外低于 R7
（emaA 1.4574 vs R7 1.4176）——归因：A 的 warmup=6s ≠ R7 的 9s（0.03×300），退火轨迹敏感；
且 B 的 EMA 沉降窗仅 93s（2.1τ）未完全收敛。结论：集成方向有效但需成员配方严格复用最佳单成员配置。

| 轮 | 改动 | val_loss | bpb | steps | 判定 | 规则依据 |
|---|---|---|---|---|---|---|
| R9 | 修正版集成：A/B 均严格复刻 R7 配方（warmup 9s、tau 60s），B 退火至 217s、seed123 | 1.4293 | 2.0621 | 1515 | ❌放弃（回滚 R7） | AD-6, AD-1 |


## 最终状态

- **最佳配置 = R7**（train.py 已恢复为 snapshots/r7.py 内容）：8L/6H/384 + drop0.25 + AdamW(wd0.1)
  + batch256 + bf16/SDPA/fused + warmup3%/cosine→0.5%@35%预算冻结 + EMA(tau60s)。
  **官方成绩 val_loss=1.4176 / val_bpb=2.0452**（R7 运行，prepare.finalize 口径）。
- 基线 R1 1.9474 → 最终 1.4176，**Δ=−0.5298（−27.2%）**。
R9 诊断：修正配方后 emaA 仍 1.4338（vs R7 1.4176）——残差疑为单种子试验方差（AD-1：未刻画，
<0.02 的差不具发布资格）+ 评估密度差（每50步 vs 40步，墙钟调度映射到不同步数）；ens 增益本次仅
−0.0045（B 沉降窗 83s=1.4τ 不足）。集成为正贡献但不足以翻过方差噪声。

- 每轮日志：r{1..9}_*.log；各版快照：snapshots/r{1..9}.py。总轮数 9/9（R1 基线 + 8 实验，全预算用尽）。





R5 ED-1：scientific=「结构性抗过拟合组合」(EMA+减Adam步数+wd)；nuisance=lr 6e-3（随 batch 重调，SU-3）；
fixed=8L/384、dropout0.25、调度形状、clip、seed、300s、预算末值口径（EMA 权重）。


R3 ED-1：scientific=n_layer×n_embd（容量）；nuisance=dropout0.15/batch64/lr3e-3（随规模常规重调，SU-3/P5）；fixed=优化器/调度形状/wd/clip/seed/300s。


ED-1 三分类（R2）：scientific=吞吐栈×正则×调度复合干预；nuisance=lr_peak 2e-3（沿基线量级+cosine 补偿）; fixed=模型 4L/128、batch32、wd/betas/clip、seed、300s。
偏离记录：R2 为复合实验（偏离 P3 单变量），依据 AD-5 + 60min 总预算约束；消融欠账：若 R2 显著改善，后续轮不再单独消融吞吐/正则/调度（方向均有先验+曲线证据）。

