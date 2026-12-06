# AGENT_LOG — ar20ng_textcnn 自主研究循环（run2）

日期：2026-12-06 · 遵循 `program.md`（定界期单变量 → 复合期声明式多变量）
指标口径：**预算末值 val_loss**（train.py 最后一行 JSON），从基线轮贯穿全程未切换（EN-6）。
keep 阈值：比当前最佳低 ≥ 0.002。训练命令（仓库根目录）：
`/home/scc/anaconda3/envs/LLM/bin/python -I examples/autoresearch-demo/train.py`
日志：每次实验前查 review-experiment journal（exp001 规划时脚本查询，其后依据本次会话内
已登记的 9 条记录决策；收尾时 `get_history --limit 20` 全量核对）。原始曲线存
`working/logs/expNNN.log`。

## 预检 + EDA

- `train.py` 与 `baseline_train.py` 逐字节一致（确为基线）；GPU RTX 4070 Ti 空闲。
- 数据：3894 docs、4 类均衡（train [0.253,0.253,0.250,0.243]）、固定划分 3115/389/390、
  vocab=20000、unk 占 token 3.9%、**35% 文档截断于 MAX_LEN=256**（`prepare.py` 固定，不可改）。
  类均衡 → CE 无需类加权；基线满足 SU-4。
- 先验：`run1/`（同实验室上轮）结论 wd=1e-3、lr=3e-4 有效；dropout/emb128/k=2 无效。
  本轮用作方向先验，所有结论仍以本轮实验为准。

## 步骤 0 — 基线（exp000）

- 结果：**val_loss 0.291778** / acc 0.9589 / 643ep / 62969 steps / 60.0s。
- 曲线诊断（tuning-playbook curve_diagnosis）：best 0.1069@ep71 后持续上升至 0.2918
  （末段 − best = +0.19）→ **病态过拟合**，协议动作 = 增加正则化。
- 快照 `snapshots/exp000_baseline.py`；journal 登记（tags: baseline, textcnn）。

## 步骤 1 — 实验循环（8 次，全部 60.0s 预算，无 bug/OOM）

本轮 study 三分类（ED-1）：scientific = 正则化与 lr 日程；nuisance = lr（正则到位后单独细化）；
fixed = 架构 TextCNN(emb64/50f/(3,4,5))、batch 32、seed 42、划分、预算、末值口径。
单一目标（P3）：消除病态过拟合并压低预算末值 val_loss。

### exp001 — weight_decay 0 → 1e-3【KEEP】
- 改动：`OPTIM.weight_decay = 1e-3`（单变量）。
- 预期：抑制 embedding（91% 参数）记忆化，消除尾部爬升。
- 结果：**0.107711**（−0.184）acc 0.9563；曲线 best 0.0833@ep40，末段−best 收敛 +0.024
  （基线为 +0.19）→ 过拟合大体修复，残留慢漂移。
- 决策：KEEP，快照 `exp001_wd1e-3.py`。复现 run1 最大收益轴（−0.198），跨运行一致。
- 规则：curve_diagnosis（验证损失中途上升 → 加正则）。

### exp002 — lr 1e-3 → 3e-4（wd 1e-3）【KEEP】
- 改动：`OPTIM.lr = 3e-4`（单变量，nuisance 细化）。
- 预期：正则到位后降 lr → 均衡态更平滑。
- 结果：**0.092497**（−0.0152）acc 0.9666；与 run1 同配置 0.090947 差 0.0015 ≈ 噪声地板。
- 决策：KEEP，快照 `exp002_lr3e-4.py`。
- 发现：曲线 best 0.0808@**ep118**——恒定 lr 下也存在「甜点后回升」，末值≈0.0925 与
  甜点差 ~0.012，成为后续实验的靶子。

### exp003 — label smoothing 0 → 0.05【DISCARD】
- 改动：`CrossEntropyLoss(label_smoothing=0.05)`（单变量，新轴：校准正则，run1 建议 #2）。
- 预期：acc 已 96.7% 而 loss 0.09，val_loss 由过度自信主导，LS 直接压置信度。
- 结果：**0.125104**（+0.0326）但 acc 升至 0.9692——LS 把目标分布平滑后模型置信度封顶
  ~0.96，在**未平滑 val CE** 记分下为每个正确预测缴校准税。
- 决策：DISCARD，回滚 exp002。教训：记分指标为 unsmoothed CE 时，LS 与记分规则相悖
  （与 run1 的 bigram 教训同构：改善边界 ≠ 改善校准指标）；LS 轴放弃。

### exp004 — lr schedule: constant → cosine-to-zero（墙钟锚定，整程）【KEEP】
- 改动：新增 `LR_SCHEDULE="cosine"`（单变量：lr 日程）。
- 预期：退火使预算**末**模型本身接近最优（末值口径下逼近 EN-3 的 best-checkpoint 收益
  而不切口径，EN-6）。
- 结果：**0.089996**（−0.0025，贴阈值）acc 0.9692；末段 std=0.00004（极稳），
  best 0.0821@ep118。
- 决策：KEEP（越过 0.002 阈值），快照 `exp004_cosine.py`。
- 规则：EN-6（口径不切换）、AD-4（预算内效率杠杆）。

### exp005 — 退火地平线 100% → 20% 预算【DISCARD】
- 改动：`ANNEAL_FRAC=0.2`（单变量：退火地平线）。
- 预期：把权重冻结在甜点（ep~118 ≈ 18.3% 预算）附近，末值=冻结值≈甜点水平。
- 结果：**0.165999**（+0.076）——冻结机制生效（ep135 后 val_loss 逐字不变），但压缩退火的
  有效 lr 积分（≈64 个满 lr epoch）低于甜点所需（≈118 个），冻结在欠训练点。
- 决策：DISCARD，回滚 exp004。教训：**甜点是 epoch 计的**，压缩退火必须保住有效 lr 积分。

### exp006 — 退火地平线 20% → 40%【DISCARD】
- 改动：`ANNEAL_FRAC=0.4`（积分≈129 满 lr epoch，覆盖甜点需求）。
- 预期：到达甜点质量后冻结，且下降沿低 lr 抑制回升。
- 结果：**0.094617**（+0.0046）；best 0.0831@ep142，但 **lr 降至 0.1-0.3×peak 期间 val 仍
  爬升 +0.011**（ep142→258），冻结点落在回升段之后。
- 决策：DISCARD，回滚 exp004。教训：退火下降沿本身助推记忆化；甜点窗口极窄，
  「缓降」方案结构性劣于「瞬时停」。

### exp007 — 硬冻结：满 lr 至 18% 预算，一步置 0【KEEP，本轮最佳】
- 改动：`LR_SCHEDULE="freeze", FREEZE_FRAC=0.18`（单变量：日程形状 cosine→freeze）。
- 预期：恒定 lr 相位使甜点稳定在 ep~118（=18.3% 预算）；瞬时冻结（3e-4→0 一步）无下降沿，
  精确停在甜点；甜点区陡峭，取 0.18 略偏早更安全。
- 结果：**0.082446**（−0.0075）**acc 0.9794 全轮最高**；ep117 冻结，之后逐 epoch 不变。
- 决策：KEEP，快照 `exp007_freeze18.py`。
- 规则依据：curve_diagnosis「末段前饱和/回升 → 不受计算约束 → **减少训练步数**」的
  日程化实现；AD-4（预算内步数分配是自由度）。诚实披露：预算后 82% 空转；
  甜点尖锐（±0.002/epoch）是复现方差源，收尾以 AD-1 刻画。

### exp008 — 复合期（AD-5 首次启用）：emb wd ×3 + freeze 0.18→0.22【DISCARD】
- 变量清单：(a) 参数组分离，embedding wd 3e-3 / 头部 1e-3——预期加重 embedding 收缩使
  甜点更晚更深；(b) FREEZE_FRAC 0.18→0.22——预期对齐推迟后的新甜点。回滚点 = exp007。
- 结果：**0.091941**（+0.0095）；甜点未推迟（ep121）且更浅（best 0.0864），冻结点（ep136）
  落在回升段。run1 全局 wd 3e-3 的负结果在参数组分离版下复现 → **wd 轴 1e-3 附近即最优，
  甜点深度不可由 emb-wd 改善**。
- 决策：DISCARD，回滚 exp007（= 最终最佳）。

## 步骤 2 — 收尾

- train.py 与 `snapshots/exp007_freeze18.py` diff 为空（最佳态确认）。
- 复跑 2 次（AD-1）：0.082446 / 0.083650 / 0.082117（极差 0.0015），acc 三次完全一致
  0.9794。改进幅度（−0.0075 vs exp004）≈ 方差 5 倍 → 发布成立。
- `get_history --limit 20` 全量核对 9 条记录无误；产出 `SUMMARY.md`。

## 技能使用记录

- tuning-playbook：ED-1 三分类、curve_diagnosis（基线/各 keep 实验）、AN-1/AN-2 意识
  （wd/lr 轴不贴边）、AD-1（复跑刻画方差）、AD-4/AD-5、EN-6（口径纪律）。
- review-experiment：每次实验后 submit（9 条），规划前查历史。
- fast-dl-training：**未调用**——本轮无吞吐类改动，所有实验 epochs 稳定在 621-646，
  无性能回归可追（AD-4 的评估密度权衡做了内联分析：每 epoch 评估开销 ~4% 预算，
  换取曲线诊断能力，保留）。
