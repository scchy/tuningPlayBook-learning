# EXPERIMENTS.md — autoresearch 台账（LM 实验室，300s 预算 / 最多 9 轮）

协议：`agents/tuning-protocol.yaml`（规则 ID 引用于各轮）；流程按 tuning-playbook skill。
**口径（EN-6，自基线轮贯穿）**：headline = `prepare.finalize()` 末行 JSON 的 `val_loss`
（= 预算末值口径，非 best-checkpoint 选择口径）；训练中监控 eval 用 bf16 autocast 包裹（诊断用），
finalize 一律 fp32。best/末值双数披露。每轮训练预算 `prepare.TIME_BUDGET_SECONDS=300s`（AN-3：固定，不入搜索空间）。

环境：RTX 4070 Ti 12GB / torch 2.10.0+cu128 / `/home/scc/anaconda3/envs/LLM/bin/python -I train.py`

| 轮 | 改动（变量清单） | val_loss | 判定 |
|---|---|---|---|
| R1 | 基线（原文 + finalize 钩子；钩子仅计量通道，训练零改动） | **1.9572**（best 1.4794@6.7k 步） | 基线 |
| R2 | [infra] TF32/SDPA/bf16/fusedAdamW/GPU常驻采样/日志窗口同步；[语义] batch 256、lr 3e-3+warmup100+cosine→10%；[容量] 8L/d384（~15M 参数）。AD-4/AD-5 复合 | **4.9296**（best 1.5156@400） | **放弃**（无正则记忆爆炸；infra 底座保留） |
| R3 | 正则化捆绑（回滚点=R2 infra）：dropout 0.15（emb/attn/mlp）+ WD 0.1 + 残差出口零初始化；容量/语义同 R2 | **2.4831**（best 1.4492@400） | **放弃**（0.15 不足以压制 15M@105ep；best 优于 R1 证明方向、量不够） |
| R4 | 正则轴单变量（P3）：dropout 0.15→0.2、WD 0.1→0.15，其余同 R3（R3@800 步 val 仍上行→按决策树取正则↑分支；容量+小初始化变体存档 train_r4_cap.py 待后续轮） | **2.1984**（best 1.4648@600） | **放弃**（方向对但量不够；bend 推迟到 40ep，anneal 救不回 end） |
| R5(启动失败) | train_r5_big@batch256：**CUDA OOM**（25M 激活 ~10GB；6s 内崩溃，未消耗训练预算） | — | 失败启动（不计训练轮；attempt 计数保守计入） |
| R5 | 容量-epochs 再平衡 + 短视界退火 + EMA（AD-5 复合，回滚点=R1）：8L/d512@drop0.25/WD0.15、batch128、init0.02、零初始化残差出口、cosine 150s 退到 0.5% 后 hold、EMA 0.997（headline=EMA 末值，EN-6 双披露） | **1.4871**（raw 1.5000；best 1.4375@600=88s） | **保留**（新冠军；弯点 88s → horizon 偏晚 ~60s，R7 校时） |
| R6 | 双成员时间分片集成（AD-6，修复版 R6b）：A/B 各 150s 相位、d512@0.25 batch128、成员 anneal ~100s（frac0.67）、每成员 EMA、predict=概率混合 log p̄；首发因 lr 分块 bug 中止（见笔记） | **1.4007**（成员 A/B=1.4336/1.4258） | **保留**（新冠军；集成溢价 −0.025；成员 hold 段 50s 无贡献→3×100s 可行） |
| R7 | 校时单变量（P3）：horizon 150s→85s（对准 R5 弯点 88s），其余同 R5 | **1.4491**（raw=EMA=best=end，215s hold 零退化） | 机制验证（freeze 完美）但 85s 退火偏早（lr 积分不足）→ 最终配置取 ~100s；改进保留入谱系、文件非冠军 |
| R8 | 3 成员 × 100s 相位集成：成员 cosine 覆盖整相位（horizon_frac 1.0 ≈ R6b 成员的 lr 积分；EMA/成员；概率混合）。原 0.85 方案依 R7 中途数据（欠训练）临场修正 | **1.4802**（成员 EMA 1.5078/1.4961/1.5117；raw@退火末≈1.4375） | **放弃**（退火终点=相位末→EMA 无收敛窗，被退火中段轨迹拖累；反证 R6b 的 hold 段价值=EMA 收敛而非浪费） |

## 分析笔记（逐轮）

- **R1 曲线诊断**（curve_diagnosis）：val 于 ~6.7k 步（~55M tokens ≈ 55 epochs）见顶 1.4794 后单调上升至 1.9572
  → 模式=「验证错误中途开始上升」→ 病态过拟合 → 动作=增加正则化。
- **R2 曲线**：15M 参数把记忆速度放大——best 1.5156@400 步（26M tokens）后爆炸（3.22→3.92→4.75，train 0.10），
  cosine 退火不能挽回（教训：**容量↑必须捆绑正则**）。infra 层（~5.3 步/s vs R1 有效 ~0.065 步/s 大批量口径）
  保留为后续轮公共底座（AD-5 回滚点声明）。
- **数据饱和背景**：语料 ~1.0M chars，300s 内 40-300 epochs；Muennighoff 数据受限缩放律：>16 epochs 边际收益骤减。
  推论：原始吞吐不再直接兑换 val_loss；optimizer 效率（Muon）、正则、容量-epochs 平衡是主杠杆。
- **R4 决策树**：R3 end≈best（正则足）→ 容量轴（d448/L10）+ emb/head 0.02 小初始化（GPT-2 惯例）；
  R3 val 仍升 → 正则↑；R3 欠拟合 → 正则↓。Muon 排 R5（ED-6：互斥优化器独立 study）。
- **R6 EMA 设计**（AD-6）：params 级 EMA，decay≈0.997（horizon~最后25%步数）；末值双披露（raw end / EMA end，EN-6），
  headline=EMA 权重的 finalize（EMA 是模型的确定性组成部分，非 val 选择机制）。
- **R5 Muon 细节**：隐藏 2D 矩阵 NS5(5 步) 正交化动量，lr 0.03·cosine，wd=0；emb/pos/head/norm/bias 留 AdamW(fused) lr 3e-3；
  全局 clip 1.0 保持（IN-2 防护）。NS5 奇异值≈1 已 CPU 冒烟验证。
- **R3 中途判读**（@1000 步，~65 epochs）：val 1.449→1.496→1.672→1.910 持续上行，train 0.75。
  dropout 0.15 不足以压制 15M@100 epochs。轴方向：正则还需加强（R4=0.2/0.15 已排队）；
  同时提示「容量-epochs 平衡」是核心轴：最优组合可能是**更大模型+更强 dropout**（FLOPs 换更少 epochs）。
  Muon（加速收敛）在此政权下优先级下调——优化不是瓶颈，泛化才是。
- **R3 终局**：end 2.4831（best 1.4492@400 步≈26M tok）。对比 R1（1.6M 无正则 283ep→end 1.957）：
  更大模型在重复数据上 val 退化**更快更狠**；anneal 到 10% 也救不回（最后 100s val 仍 +0.3）。
- **核心机制判读**：end-of-budget 口径下，灾难=「仍在高 lr 训练 + 已深度记忆」。
  两条出路：(a) 容量-epochs 再平衡（FLOPs/step ↑ → epochs ↓ 到 ~40-55）+ 强 dropout；
  (b) **早退火短视界**：cosine 在 t<300s 内退到 ~0 后 hold（WSD 变体）——把 end 变成「自然最优点的
  完整退火版」，无任何 val 选择机制（EN-6 口径不破）。R5 取 (a)+EMA；若时序失准，R6 用 (b)。
- **R4 中途**（15M@0.2/0.15）：bend 推迟到 ~600 步（39M tok≈40ep），800 步 1.59。
  正则轴方向确认：0.2>0.15，但 105ep 下 end 仍难保全 → 短视界退火（R5）成为主赌注。
  tokens-at-bend 估计：d15/p0.15≈26M，d15/p0.2≈39M → d25/p0.25 的 bend ∈ ~[30,50]M tok ≈ [100,220]s，
  R5 horizon=150s 居中；R6/R7 按 R5 曲线二分。

- **R5 OOM 教训**：25M@batch256 的 backward 激活 ≈ 17·d·tokens·2B ≈ 9GB + 优化器/参数 → 爆 12GB 卡。
  batch 128 等价 tokens/s（compute-bound），步数×2。后续所有 d512 变体 batch=128。
- **R5' 中途**（25M@0.25, batch128, horizon150s）：bend=step600@88s（26M tok≈26ep）——
  与 R2/R3 的 26M 惊人一致（tokens-at-bend 对容量/正则的敏感度低于预期；~26M tok 是该语料的「记忆拐点」）。
  horizon 150s 偏晚 → anneal 中后段 val 微升（1.4375→1.4609@800）；EMA 吸收部分。
  推论：最优 horizon ≈ 90-110s；R6 集成成员 horizon_frac=0.67（~100s/相位）。
- **R6 中止记录**：R6 首发在 ~80s 处被主动中止——发现 train_phase 的 lr 只在外层块（100 步）更新，
  warmup 实际缺失（首发 val 2.14@600 vs 正常 ~1.44），继续跑只会产生不可归因的坏数据。
  已修复（每步更新 lr）并以固定版重发（R6b，logs/r6b.log）。轮次计数（保守）：完成 300s 的实验轮
  = R2/R3/R4/R5/R6b/R7/R8 = 7 ≤ 8；R5-OOM 与 R6-中止均为未完成启动。
- **R7 终局判读**：85s 退火实现「完美冻结」（end=best=1.4492，其后 215s 零变化——hold 机制彻底成立），
  但成员质量 < R6b 成员（1.4492 vs 1.4258/1.4336）：退火太早 → lr 积分不足。
  结论：**成员退火终点 ~100s 是甜点**（弯点 88s 附近收尾、兼顾学习积分）；R8 成员改整相位 cosine。
- **R6b 成员 hold 段零贡献 + R7 冻结零退化** 共同说明：min-lr(0.5%) 下模型事实上不动——
  hold 段的唯一价值是给 EMA 收敛时间（EMA horizon ~50s 足够）。100s 相位即完整成员。
- **R8 终局判读（反证实验）**：成员 raw@退火末 1.4375（质量与 R6b 成员相当），但 EMA-end 1.50——
  退火终点与相位末重合时，EMA（horizon≈50s）仍在平均退火中段的高 lr 权重。
  **hold 段的真实价值 = EMA 收敛窗**（此前「无贡献」的判断只对 raw 权重成立，对 EMA 不成立）。
  2×(100s 退火 + 50s hold) 结构是该家族在 300s 内的实证最优（成员质量 × EMA 收敛 × 集成规模三者的平衡）。
- **最终冠军**：R6b（train.py = snapshots/r6b_ens2_champ.py），val_loss **1.4007**（val_bpb 2.0208）。
  完成实验轮 R2-R8 共 7 轮（≤8），另有 2 次未完成启动（R5-OOM、R6-首发中止）。
