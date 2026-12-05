# Autoresearch 实验报告：三臂对照实验

> karpathy/autoresearch 式实验室 + 技能消融实验。**所有数字来自真实运行**，
> 每个 agent 的完整飞行记录（transcript.md）、实验日志与代码快照都在本目录。

## 1. 实验室架构

仿 [karpathy/autoresearch](https://github.com/karpathy/autoresearch)：

| 文件 | 角色 | 谁能改 |
|---|---|---|
| `prepare.py` | 数据（20 Newsgroups 4 类，3894 篇）、固定 8:1:1 划分、评估口径、**60s 墙钟预算** | 🔒 无人可改 |
| `train.py` | TextCNN + 优化器 + 训练循环——实验对象本身 | ✅ 仅 agent |
| `program.md` | 研究组织代码（循环规则、门槛、预算） | ✍️ 仅人类 |

交互式流程图（archify 渲染）：[`diagrams/autoresearch-loop.html`](./diagrams/autoresearch-loop.html)
指标与三臂对比可视化：[`run-viz.html`](./run-viz.html)（浏览器本地打开）

发射方式：`claude -p` 无头 agent，`--output-format stream-json` 全程录制。

## 2. 三臂设计（技能消融）

| 臂 | 技能 | 任务书 | 隔离方式 |
|---|---|---|---|
| **A 主循环** | tuning-playbook + fast-dl-training + review-experiment | program.md（纪律版） | 仓库内运行 |
| **B 对照** | 无 | 裸任务书 | 仓库外 `/tmp/ar-control`（看不到任何 skill） |
| **C 仅 fast-dl-training** | fast-dl-training | 裸任务书 + 一行技能提示 | 仓库外 `/tmp/ar-fastdl`（只装这一个 skill） |

三臂同一数据、同一评估函数（`prepare.evaluate`）、同一 60s 预算、同一基线 train.py。

## 3. A 臂结果：纪律型调参（已完成）

9 次实验（基线 + 8），**2 keep / 6 discard / 0 bug**，val_loss **0.3043 → 0.0909（−70%）**。

- 最大杠杆：weight_decay 0→1e-3（−0.198，占全部收益 ~93%），wd 轴四点定界不贴边（AN-1）
- 第二杠杆：lr 1e-3→3e-4（−0.015）
- 0.002 门槛两次正确拦截噪声级"改进"（−0.0007 / +0.0008）
- 复跑 ×3：噪声地板 ±0.001 < 门槛，决策未被噪声翻转（AD-1）
- **每个数字可归因**：单变量纪律 + 回滚快照 + 日志 parent_id 链

详见 [`SUMMARY.md`](./SUMMARY.md)（agent 自写）、[`transcript.md`](./transcript.md)（743 行飞行记录）。

## 4. B 臂结果：自由型系统重设计（已完成）

9 次实验，自报 val_loss **0.2296 → 0.0317**（acc 0.9923，389 篇仅 3 错）。

但与 A 臂的数字**不能直接比**，因为发生了三件事：

1. **基线漂移**：exp0 直接以 wd=1e-2 版本当基线（原始基线是 0.3043）
2. **口径漂移**：exp1 起改报"历史最优检查点"而非终值（裸任务书未锁口径）
3. **系统漂移**：exp3 起从单模型走向**时间分片集成**（60s 切 10-14 片训独立成员，
   几何平均 + top-M 成员选择 + 温度校准 + word-dropout + bagging）

对照组展示了惊人的工程创造力（集成、校准、bagging 一气呵成），但：
- 每次 5-7 个变量混杂，**归因不可能**
- 前后实验口径不一致，早期比较是 apples-to-oranges
- 它优化的是一个新系统，而非对基线系统的理解

详见 [`control/SUMMARY.md`](./control/SUMMARY.md)、[`control/transcript.md`](./control/transcript.md)。

## 5. 三臂对比：纪律、自由与工程化

| 维度 | A（3 技能） | B（无技能） | C（仅 fast-dl-training） |
|---|---|---|---|
| 起点 val_loss | 0.3043（原始基线） | 0.2296（自定义 wd=1e-2） | 0.0925（**见下方瑕疵说明**） |
| 终点 val_loss | 0.0909 | 0.0317 | 0.0625 |
| 终点形态 | 单模型 TextCNN | 12 成员集成+校准+bagging | 4 成员集成+EMA+细粒度评估 |
| 结论可归因 | ✅ 单变量+定界 | ❌ 多变量混杂 | 🟡 混杂但每步有机制解释 |
| 指标口径 | ✅ 全程终值 | ❌ 中途改报最优 | 🟡 中途改报最优但**双数披露** |
| 实验数/keep | 9 / 2 | 9 / 6 | 6 / 3（时间预算耗尽）|
| 特色行为 | wd 轴四点定界 | 无所不用（校准/bagging） | **机制级归因**：loss/K 放大 coupled-wd 正则 4 倍导致 E3 欠拟合；诊断 launch-bound 后用 25% 预算换 6× 评估密度 |

> ⚠️ **C 臂设置瑕疵（如实披露）**：C 的 train.py 是在 A 臂完成后复制的，起点即 A 的
> 最佳配置而非原始基线。因此 C 的「−32.5%」是在 A 终点之上的增益，三臂绝对数字不可
> 横比；但各臂**内部**的实验行为对比仍然成立。

**三臂收敛于同一组杠杆**（互相独立发现）：①强正则是小数据的第一要素；②best-checkpoint
+ 集成是第二大收益（A 臂的 program 禁了它，B/C 臂都撞了上去）。这既交叉验证了
Playbook 对正则/EN-3 的强调，也暴露了 A 臂纪律的代价。

## 6. C 臂结果：性能技能导向的工程化路径（已完成）

6/8 次实验（时间预算耗尽），起点 0.0925 → **0.0625**（acc 0.964→0.982）。

- fast-dl-training 的签名行为清晰可见：benchmark 吞吐（~1040 steps/s）、
  正确诊断 launch-bound、`_foreach` EMA、数据常驻 GPU
- 最有价值的失败：E3 集成把 loss 除以 K，**coupled weight decay 的有效正则被放大 4 倍**
  导致欠拟合——这是把「等价优化 vs 语义改变」的分界用到极致的例子
- E6 的取舍很 fast-dl：花 25% 预算做 45ms 细粒度评估，换 6× 的 best 捕获密度

详见 [`fastdl/SUMMARY.md`](./fastdl/SUMMARY.md)、[`fastdl/transcript.md`](./fastdl/transcript.md)（1081 行）。

## 7. 产出的改进（已落实到仓库）

1. **program.md**（本目录）：增加「复合实验」条款——超参定界完成后，允许声明式多变量
   改动（须写明假设、涉及变量与回滚点）
2. **program.md**：指标口径允许 best-checkpoint（Playbook EN-3 本就推荐），但必须
   **从基线轮统一启用**，杜绝 B/C 臂式的中途漂移
3. **agents/tuning-protocol.yaml**：AD 阶段新增规则——固定墙钟预算下，训练效率杠杆
   （更多步数/更高评估密度）与模型改动同等优先；并新增 EN-3 执行细则（双数披露：best 与终值同报）
4. **实验方法论**：多臂消融必须从**同一冻结起点**复制实验室（C 臂瑕疵的教训）

## 8. 产物地图

```
examples/autoresearch-demo/
├── REPORT.md          ← 本报告
├── run-viz.html       ← 三臂指标对比可视化（本地浏览器打开）
├── diagrams/          ← archify 交互流程图 + candidate 源
├── program.md         ← A 臂任务书（纪律版）
├── SUMMARY.md / AGENT_LOG.md / transcript.md   ← A 臂全程记录
├── snapshots/         ← A 臂代码快照（exp000/002/005）
├── working/           ← A 臂实验日志（review-experiment JSONL）
├── control/           ← B 臂全部产物（program/EXPERIMENTS/SUMMARY/transcript/snapshots/train.py）
├── prepare.py / train.py（= exp005 最佳配置）
└── rerun.sh           ← 一键复现 A 臂（claude -p 发射器）
```
