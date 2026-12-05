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

## 5. A/B 对比：纪律与自由的真实权衡

| 维度 | A（3 技能） | B（无技能） |
|---|---|---|
| 最终 val_loss（各自口径） | 0.0909 | 0.0317 |
| 系统形态 | 单模型 TextCNN | 12 成员集成 + 校准 |
| 每个结论可归因 | ✅ 单变量 + 定界 | ❌ 多变量混杂 |
| 指标口径一致 | ✅ 全程终值 | ❌ 中途改报最优 |
| 基线锚定 | ✅ exp000 不动 | ❌ 自定义起点 |
| 实验记忆 | ✅ journal + parent 链 | 手写表格 |
| 回滚纪律 | ✅ 6/6 | ✅（自发，2 次）|

**核心发现**：技能买到的不是"更高的分数"，而是**可比性与归因能力**；
自由度买到的是**更大的探索半径**（A 臂的单变量纪律使它不会尝试集成这类系统级改动）。
两者不是对立，是先后：纪律适合建立理解，自由适合榨取性能——理想的研究组织应当
在理解建立后显式放宽到复合实验。

## 6. C 臂（仅 fast-dl-training，运行中）

假设：性能技能在固定预算下应直接转化为更多训练步数 → 更低 val_loss。
结果待补。

## 7. 对仓库产物的改进清单（由本实验得出）

1. **program.md**：增加「复合实验」条款——允许声明式多变量改动（写明假设与回滚点），
   在超参定界完成后解锁
2. **program.md**：指标口径允许 best-checkpoint（这本就是 Playbook EN-3 的推荐），
   但必须从基线轮统一启用
3. **tuning-protocol.yaml**：AD 阶段增加「预算受限时优先考虑训练效率杠杆（更多步数）」
4. （待 C 臂结果补充）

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
