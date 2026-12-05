# Autoresearch 全过程记录（飞行记录仪）

> **这是一次真实执行的记录，不是设计稿。** 以下每个数字都由
> [`rerun.sh`](./rerun.sh) 可复现（纯 CPU，全程约 2~3 分钟）。
> agent 遵循 [`agents/tuning-protocol.yaml`](../../agents/tuning-protocol.yaml)
> 的四阶段协议（setup → experiment_design → analysis → adoption），
> 每个决策点标注了引用的规则 ID。

- **任务**：sklearn digits（8×8 手写数字，1797 样本，10 类）上的 MLP 分类
- **训练栈**：纯 numpy 手写 MLP + SGD(momentum)/Adam（零深度学习框架依赖，
  与采样器同一哲学）；单次训练 ~0.3s
- **工具**：`tools/quasi_random_search.py`（shifted Halton 准随机搜索）
- **总预算**：12+12+8 个 study 试验 + 15 次重复 + 11 次诊断运行 ≈ 60 次训练

---

## Round 0 — setup：基线与 trial variance

**闸门 `before_first_run`**：pipeline 可跑 ✓ 评估指标（val acc）✓ 初始配置
满足 SU-4（Adam + lr=1e-3 + 64 隐层，简单快速）✓

对基线配置跑 5 个随机种子（AD-1 的前提——先知道噪声有多大）：

| 指标 | 值 |
| --- | --- |
| accs | 0.9611 / 0.9833 / 0.9833 / 0.9778 / 0.9778 |
| **mean ± std** | **0.9767 ± 0.0091** |

📌 记住这个 **σ≈0.9pp**：后面任何「提升」小于它，都只是抽到了好种子。

## Round 1 — experiment_design：SGD vs Adam

**目标（一句话，P3）**：*在各自调好学习率的前提下，SGD(momentum) 与 Adam
谁的验证精度更高？*

**三分类表（ED-1，经确认）**：

| 超参数 | 类别 | 依据 |
| --- | --- | --- |
| optimizer | **scientific** | 本轮要回答的问题 |
| lr, momentum / beta1 | **nuisance** | 不调好无法公平比较（ED-6：两个独立 study） |
| hidden_dim=64, epochs=60, batch_size=64, weight_decay=0, seed | **fixed** | 结论限定在此设置内 |

**执行**：准随机搜索各 12 trials（`trials/sgd.jsonl`、`trials/adam.jsonl`），
`max_train_steps` 固定不进搜索空间（AN-3）。

**结果**（详见 `results/sgd.csv`、`results/adam.csv`，图 `plots/axis_*.png`）：

| study | 最佳 | 次观察 |
| --- | --- | --- |
| SGD（lr∈[1e-3, 2]） | **0.9889** @ lr=0.0175, mom=0.93 | lr=1.26 仍有 0.9833；无发散 |
| Adam（lr∈[1e-5, 3e-2]） | **0.9889** @ lr=0.028 | ⚠️ **最佳点贴上边界（0.03）** |

**AN-1 触发**：Adam 的最佳点落在搜索空间边缘 → 按规则必须扩维重跑，
否则可能错过真正的最优。

## Round 2 — analysis：AN-1 扩维闭环

Adam 空间扩到 lr∈[5e-3, 0.3] 再跑 8 trials（`results/adam_ext.csv`）：

| lr | 0.008 | 0.013 | 0.029 | 0.037 | 0.061 | 0.103 | 0.171 | 0.286 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| acc | 0.972 | 0.967 | **0.9889** | 0.978 | 0.978 | 0.983 | 0.978 | 0.961 |

✅ 真最优在 **lr≈0.029（内部）**，向上单调退化——边界怀疑被数据关闭。
这次扩维没有涨点，但**排除了一个未知**：这正是 P2「探索优先」的价值。

## Round 3 — instability：修复阶梯实战

**探测（IN-1）**：momentum=0.99 下扫极端学习率（30 epochs）：

| lr | 2.0 | 3.0 | 4.0 | 5.0 | 10.0 |
| --- | --- | --- | --- | --- | --- |
| 结果 | ok, 0.667 | ok, 0.578 | **发散** | **发散**(step 460) | **发散** |

- `unstable_base_learning_rate ∈ (3, 4]`；梯度范数爆到 ~1e153
- lr∈[2,4] 区间「稳定但退化」——不稳定性已迫使使用过小学习率，**IN-4 成立，值得修**
- IN-3 复核：对 lr=5 逐 step 评估（`results/edge_nofix_1step.curves.csv`），
  精确捕捉到 step 460 的崩溃

**fix_ladder 按序执行（命中即止）**，目标 lr=5：

| 阶梯 | 尝试 | 结果 |
| --- | --- | --- |
| step 1 warmup | warmup_steps ∈ {50, 150, 400} | ❌ 全部随后发散（最佳仅 0.85~0.94） |
| **step 2 gradient clipping** | clip=5（稳定运行梯度 p90 的量级，IN-2） | ✅ **稳定收敛至 0.9778** |
| step 3+ | 未执行 | 命中即止 |

> 为什么 warmup 失败：momentum=0.99 的有效学习率 ≈ lr/(1−m)=500，
> 该不稳定不是「初期初始化」问题，warmup 无法根治；裁剪直接限制每步更新幅度。
> 图见 `plots/instability_ladder.png`（红：无修正发散；橙：warmup 延迟发散；
> 蓝：clipping 稳定）。

**本轮发布的是管道能力**（P4：能力增益 > 一行 clip 代码的复杂性）：
> ✅ RELEASE：pipeline 新增 gradient clipping，使 lr=5 可稳定训练（0 vs 0.9778）。

## Round 4 — adoption：协议拦下了两次「假提升」

两个并列最佳（单次均 0.9889）各跑 5 种子复测（AD-1），对照 R0 基线：

| 候选 | 单次最佳 | 5 种子 mean±std | vs 基线 0.9767 | σ_diff | 判定 |
| --- | --- | --- | --- | --- | --- |
| SGD lr=0.018, mom=0.93 | 0.9889 | 0.9744 ± 0.0084 | **−0.23pp** | ~1.2pp | ❌ 拒绝（更差） |
| Adam lr=0.029, β₁=0.89 | 0.9889 | 0.9822 ± 0.0073 | **+0.56pp** | ~1.2pp | ❌ 拒绝（提升 < 噪声） |

- σ_diff = √(0.0091² + 0.0073²) ≈ **1.2pp** > 0.56pp：Adam 候选的提升
  **在再训练方差之内**（AD-1）。单次的 0.9889 是幸运种子。
- 任务本身已接近性能天花板（≈0.98~0.99），任何超参数改动都难以产生
  超过噪声的改进——协议正确地拒绝把噪声发布为成果。
- AD-3：仅对发布候选评测试集（SGD 0.9667 / Adam 0.9889），未发布则不消费测试集。

**最终结论**：本轮循环唯一发布的是 Round 3 的 clipping 能力；
两个配置点维持原 baseline。若要继续推进 Adam 候选，协议给出的下一步是
增加种子数做配对比较（把 σ_mean 压到 <0.56pp 需 n≳16）。

---

## 协议的四次实质干预（为什么需要它）

| # | 时刻 | 规则 | 拦下了什么 |
| --- | --- | --- | --- |
| 1 | R1→R2 | AN-1 贴边扩维 | 在过窄空间里得出「lr=0.03 最优」的错误结论 |
| 2 | R3 | IN-1/IN-4 | 把「稳定但退化」识别为可修问题而非任务上限 |
| 3 | R3 | fix_ladder 命中即止 | 在 warmup 上无谓扫描更多数量级，直接换到 clipping |
| 4 | R4 | AD-1/P4 | **把 −0.2pp 的退步和 +0.6pp 的噪声当成涨点发布** |

没有协议的 agent（或人）最可能的剧本：看到 0.9889 > 0.9767 → 宣布调参成功 →
发布 → 下个季度发现复现不了。**这份记录存在的意义就是展示如何不落入这个剧本。**

## 复现

```bash
bash examples/autoresearch-demo/rerun.sh     # 约 2~3 分钟，纯 CPU
```

| 产物 | 路径 |
| --- | --- |
| 搜索空间定义 | `spaces/*.json` |
| 采样器产出的试验 | `trials/*.jsonl` |
| 每次运行的指标与曲线 | `results/*.json`、`results/*.curves.csv` |
| 汇总表 | `results/sgd.csv`、`results/adam*.csv`、`results/*_variance.json` |
| 图 | `plots/axis_*.png`、`plots/curves_*.png`、`plots/instability_ladder.png` |
