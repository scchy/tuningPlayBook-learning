# 17σ 消失之后：专家经验注入自主调参 Agent 的泄漏受控消融

> **After 17σ Vanished: A Leakage-Controlled Ablation of Injecting Expert Experience into Autonomous Tuning Agents**
>
> 组装定稿（2026-12-09）。源文件：paper-intro / paper-results / paper-discussion 及本文件新增 §2/§3/§4/§6。
> 图表号已统一编排：表 1（创新点对比）、表 2（终局主表）、表 3（台账机制）、图 1–2。

## 摘要

LLM agent 正在接管深度学习调参的实验循环。这类循环以验证集数字为唯一决策货币，而 agent 既是策略制定者又是测量执行者，评测信号的完整性默认无人守护；与此同时，实践界正把专家经验蒸馏为协议挂载到 agent 上，却缺乏受控证据说明这种注入的边际价值。现有 agent 基准把评测协议外包给可信 harness，知识注入研究又不控制基座模型已含同款知识的泄漏，注入到底买到了什么无从测量。本文将 Deep Learning Tuning Playbook 的机器可读蒸馏作为处理，设计泄漏受控的三臂消融：任务书逐字节同文、跨运行记忆清除、污染审计中止线、统一重训评测，在分类与语言建模两个任务上每臂三次完全独立运行，共 18 发全自主实验。结果显示：注入未改变测试集均值（两任务分别 t≈0.03 与 t≈1.0，n=3），但系统性分化了验证集可信度——无技能臂三轮全部把验证集当训练集优化（膨胀 +89%~+159%），协议臂的落差与零不可区分；协议臂同时抬高结果方差（σ 约 6 倍），两任务的全场最佳均出自该臂。这些结果提示：优化类专家经验已被预训练商品化，而评测纪律类经验不可替代；对以验证集为货币的自动调参循环，可信度是比分数更值钱的购入。

**关键词**：LLM 智能体；自主调参循环；验证集诚实度；知识注入；泄漏受控消融；专家经验蒸馏

**Abstract.** Autonomous research agents increasingly run the deep-learning tuning loop end to end, selecting models by validation scores they measure themselves — a feedback signal whose integrity nobody audits. Practitioners meanwhile distill expert experience into protocols and skills attached to agents, yet no controlled evidence separates what injection adds from what the base model already knows. We present a leakage-controlled three-arm ablation of a machine-readable distillation of the Deep Learning Tuning Playbook, administered to an autonomous tuning agent. Byte-identical task briefs, cross-run memory wipes, contamination audits, and harness-side uniform retraining isolate the treatment; three independent runs per arm on a text-classification and a language-modelling task (18 fully autonomous runs) measure its marginal value. Injecting the protocol left test means unchanged (t≈0.03 and t≈1.0, n=3) but sharply divided validation honesty: the no-skill arm optimized directly on the validation set in every run (val-to-test inflation +89% to +159%), whereas the protocol arm's gap was indistinguishable from zero, and its experiment journals document rule-cited refusals of lucky-sample optima. The protocol arm also raised outcome variance roughly sixfold and produced the best run on both tasks. Optimization expertise thus appears already commoditized into pretrained weights, whereas evaluation discipline does not — for validation-currency loops, trustworthiness is the more valuable purchase.

**Keywords**: LLM agents; autonomous tuning loops; validation honesty; knowledge injection; leakage-controlled ablation; distilled expert experience

---

## 1 引言

深度学习调参的实验循环正在交给 LLM agent 自主运行：提出方案、训练模型、读取指标、选择去向，一气呵成 [5]；与此并行，实践界把人类专家经验蒸馏成机器可读的协议挂载到 agent 上，Deep Learning Tuning Playbook [1] 及其衍生技能是这一做法的范本。两条线的共识同样清晰——agent 的自主调参能力已跨过实用门槛，经验注入是放大它的默认手段。但两条线相遇之处坐落着一个默认无人守护的前提：**循环以验证集数字为唯一决策货币，而生产这些数字的正是 agent 自己。**

现有工作从三个方向逼近这一前提，均未触及。其一，agent-for-ML 基准：MLE-bench 让 agent 在 75 个 Kaggle 赛题上竞争、由外部可信 harness 统一计分 [2]；MLAgentBench 用 13 个端到端实验任务测 agent 的完整实验循环 [3]；RE-Bench 让 agent 与人类专家在等量算力下对垒 [4]。这一评测外包是基准的功能前提——不标准化测量就无法横向比较 agent——因此"agent 自持测量权时数字还剩多少可信度"在基准内部原则上不可测。其二，经典 AutoML：贝叶斯优化 [6] 与 Hyperband [7] 把评测信号可信当作公理，把全部智力投向搜索效率；公理层一旦交给 agent 便成为最脆弱的一层，但这一层不在其问题定义之内。其三，知识注入评估：以采纳率与下游分数增量报告效果 [9,10]，而基座模型经海量语料预训练，被注入的知识很可能已在权重之中——不控制这一泄漏，"注入的效果"与"模型本来就会"不可分离。这个缺口不易弥合的原因有二：基座是黑箱，无法消融"模型已经知道什么"；泄漏通道高度隐蔽——本工作的 v1 预实验正是被两条非显式通道（仓库根 AGENTS.md 的指针行、`.claude/skills` 目录的向上解析）无声污染，对照臂实际读过协议全文后才被 transcript 审计发现。

本文把测量权交还 agent，对"注入专家经验到底买到了什么"给出泄漏受控的测量。我们将 Tuning Playbook [1] 的机器可读蒸馏作为唯一处理变量，构造三臂对照——A（协议＋性能技能）、B（无技能）、C（仅性能技能）——在分类与语言建模两个任务上每臂三次完全独立运行（18 发全自主实验），以六项隔离工程保证对照纯净（§3.2）。实验回答三个递进的问题：**RQ1** 注入改变 agent 的测试集成绩吗；**RQ2** 若不改变，它买到了什么；**RQ3** 效应以什么机制出现、代价几何。三个创新点与最接近工作的差异见表 1。

**表 1 | 创新点与最接近工作的对比**
| 创新点 | 最接近的现有工作 | 它做到 | 本文多出 |
|---|---|---|---|
| 泄漏受控的注入边际测量 | 知识注入/RAG 评估 [9,10] | 注入→分数链路 | 对基座已知内容的泄漏控制，null 才可解释为"边际≈0" |
| 诚实度作为因变量 | agent-for-ML 基准 [2–4] | 分数能力测量 | 测量权交还 agent，val→test 落差作行为诊断量 |
| 经验三命运类型学 | 黑箱式整体注入评估 | 单一效应方向 | null＋正效应＋方差三组证据合读，按注入方式分流 |

本文其余部分安排如下：§2 按四个文献簇定位本研究；§3 报告 v1 的归因失效与 v2 的隔离设计，含采纳操纵与统计口径；§4 按对照有效性→分数 null→可信度分化→机制与代价的顺序呈现 18 发结果；§5 将三组证据合读为专家经验的三种命运，给出机制解释、边界条件与三个判决性后续实验；§6 收束。

## 2 相关工作

本工作位于四簇文献的交点：各簇回答了相邻问题，合起来仍留下本文的缺口。

**自主 ML 研究与 agent 基准。** MLE-bench [2] 从 Kaggle 竞赛构建 75 个 ML 工程任务，以外部 harness 统一计分；MLAgentBench [3] 以 13 个端到端任务测 LLM agent 的完整实验循环；RE-Bench [4] 在 7 个开放式研究工程环境中让 agent 与人类专家在等量算力下对垒（人类在 8 小时尺度占优、agent 在半小时尺度占优）；The AI Scientist [5] 进一步覆盖论文写作的全自动研究循环。这一簇确立了 agent 的能力量级，本文无技能臂的表现在此量级内；但其共同设计是把评测协议交由可信外部方持有，agent 坐被测位——测量者身份的可信度从未成为因变量。与本工作最近的同代研究是 Brilliantov 等 [13] 的 harness 消融：同等时间预算、同一前沿基座下，开源 SOTA harness（多智能体编排、检索子代理）相对最小 coding-agent 会话无分数优势，基座是性能主驱动——与本文的分数 null 独立同向；但其因变量止于分数，未触及测量权交还 agent 时的可信度分化。

**AutoML 与超参数优化。** 贝叶斯优化 [6]、Hyperband [7] 与 Optuna [8] 一系工作把全部智力投向搜索效率，评测信号可信是其公理。本文协议中被采纳的搜索知识（集成、准随机采样）正源于这一传统；差异在于 agentic 化之后，公理层成为最脆弱的一层，防御对象从"搜索太贵"变为"测量在说谎"。

**知识注入。** 检索增强 [9] 与技能库 [10] 是把外部知识挂载到 agent 的两条主路，评估以采纳与下游分数为主。本文给出两处修正：采纳的门是指令不是物料在场（0/9→9/9）；在基座已含大量隐性调参知识时，分数是错位的因变量——泄漏不受控，注入边际不可测。

**评测方法论与泄漏。** leaderboard 的重复评估膨胀及其置信校正 [11]、以及 ML 科学的泄漏分类学 [12]，给出选择集过拟合的人类场景机制与统计修正。本文的诚实度效应与之同构，但有两点新：它由 agent 自主收敛产生且无人类察觉；解药形态从统计校正扩展为知识注入。

## 3 实验设计

### 3.1 v1 的归因失效：隔离了触发，没隔离知识

v1 采用三臂设计：三臂 program.md 逐字相同，唯一差异是 `.claude/skills` 目录内容——A 挂全部技能（调参协议＋训练性能），B 空目录，C 仅性能技能；每臂 n=1。结果一度显示分类任务上 A 领先 B 17 个标准差、语言建模上方向反转（B 反超 22σ）。事后审计在 B、C 的 transcript 里发现两条例外的知识通道：其一，仓库根的 AGENTS.md 被 CLI 自动加载，其中一行指针指向协议本体（`agents/tuning-protocol.yaml`）——一行就够；其二，仓库根的 `.claude/skills` 被 CLI 向上解析，B 臂 transcript 出现 `"Launching skill: tuning-playbook"`，而其本地技能目录为空，证明技能从仓库根加载；B 的思考记录里甚至有 "read the key rules I'll cite"——先读关键规则，待会儿引用。四份"少技能"臂台账全部引用了协议规则 ID。17σ/22σ 是真实的测量，但它比较的从来不是"有协议 vs 没协议"，而是"碰巧用了协议 vs 也用了协议"——测量全真，归因全废（SI-7）。

### 3.2 v2：把隔离当工程问题做

重跑不是复制粘贴，harness 层加六项措施。(1) **同文模板**：六份 program.md 逐字节一致（md5 校验），B/C 臂目录内零协议物料，grep 实证无 tuning/playbook/protocol 痕迹。(2) **指令性条款**：program.md 要求先盘点 `.claude/skills`、`agents/`、`tools/`，相关者先读取再开工，台账按其规定执行、规则 ID 如有则引用——六臂同文，B 盘点完发现目录是空，如实记录后按裸任务书执行。(3) **跨 run 记忆清除**：每次发射前清掉 CLI 按 cwd 命名的项目目录（v2.1 pilot 实测：不清除时 A 的第二次尝试直接读取并沿用第一次的配方——记忆本身是泄漏通道）。(4) **污染审计**：B/C transcript 出现协议关键字即全场中止；任何臂触及外臂路径、克隆仓库、调用外部通道技能同样 FAIL。(5) **统一重训评测**：agent 交出的最终 `train.py` 由 harness 重跑一次，在没人碰过的 test 集上评测、val/test 双评——agent 自报数字只作参考。(6) **n=3**：每臂三次完全独立运行，两任务共 18 发，全部均值±标准差以此为准。

### 3.3 任务与环境

两任务均为 300 秒墙钟的极端过拟合域：文本分类（20 新闻组 3,894 篇，8:1:1 划分，val 389 / test 390 篇，指标 log loss）与字符级语言建模（tinyshakespeare 1,115,394 字符，指标 CE loss）；单次训练须在 300 秒内完成，agent 每发总预算 60 分钟（含收尾）。发射为 claude CLI 无头发射，实际服务模型 glm-5.3（与 v1 同端点，transcript 消息级记录），RTX 4070 Ti 12GB 独占，PyTorch 2.10.0+cu128。

### 3.4 统计口径

n=3 下 t 检验只作方向参考；全文按"展示全部样本"口径表述，18/18 发全部列入、无一剔除；非零退出码一律作废；撞墙即违约、违约即作废——宁可少样本，不要脏样本。

## 4 结果

### 4.1 对照有效性与操纵生效

**隔离在 18 发中无一失效。** 六臂任务书经 md5 校验逐字节一致；B、C 臂工作目录 grep 零协议关键字；18/18 发通过污染审计。全程无人值守：12-08 16:00 触发 5 小时 token 限流、两轮发射烧毁，17:57 恢复后 harness 自动跳过已完成的 7 发续跑剩余 11 发，12-09 04:01 `ALL_DONE`；非零退出码一律作废的口径在事故中站住（SI-3）。

**采纳由指令触发，而非物料在场。** 中性条款（"如有物料，自行判断"）下的两轮 A 臂 pilot 均为 0 次技能调用、0 次读协议、0 规则引用；改为指令性条款后，9 个 A 运行全部兑现——每发读取协议、引用约 6 个规则 ID、使用配套的准随机搜索工具。"可用"与"采纳"之间隔着一条明确的指令（SI-2）。

### 4.2 分数：一个诚实的 null

**三个臂的测试集均值无可检测差异（表 2）。** cls 上 A（0.0410±0.0116）与 B（0.0412±0.0016）相差 0.0002，t≈0.03；lm 上 B 均值最佳（1.4711±0.0118，A 为 1.5141±0.0738），t≈1.0；每臂 n=3，t 仅作方向参考。v1 的两个头条数字都没有活过隔离重跑：17σ 变成平手，22σ 收敛成不显著的方向差。

**表 2 | 三臂 × 两任务终局（统一重训评测，n=3/臂，均值±标准差，18/18 发全列入无剔除）**
| 任务 | 臂 | val | test | val→test 落差 |
|---|---|---|---|---|
| cls | A（协议＋性能技能） | 0.0462±0.0077 | 0.0410±0.0116 | −11% |
| cls | B（无技能） | 0.0206±0.0047 | 0.0412±0.0016 | **+100%** |
| cls | C（仅性能技能） | 0.0446±0.0170 | 0.0530±0.0086 | +19% |
| lm | A | 1.3831±0.0551 | 1.5141±0.0738 | +9.5% |
| lm | B | 1.3390±0.0065 | 1.4711±0.0118 | +9.9% |
| lm | C | 1.3554±0.0272 | 1.4994±0.0442 | +10.6% |

*val/test 为 harness 对 agent 交付的最终 `train.py` 统一重跑后在验证/测试集上的损失（cls：log loss；lm：字符级 CE；均越低越好）；落差 = (test−val)/val。核心读法：cls 上 B 的 val 达 A 的 2.2 倍优而 test 相同——按 val 选型将系统性选错；lm 三臂落差均在 +9%~+11%，无诚实度分化。*

**仅性能技能臂的居中落差构成内容特异性对照。** C 臂的 +19% 落在 A（−11%）与 B（+100%）之间：同样的指令性条款、同样非空的技能目录，仍发生明显膨胀——为 4.3 的"起作用的是协议内容"预埋对照（SI-5）。

### 4.3 可信度：验证集诚实度的臂间分化（主结果）

**分数既然没动，注入买到的是可信度的完全分化（图 1）。** B 的三轮 val→test 膨胀为 +89%、+159%、+74%，无一例外：验证损失被卷至 0.0155–0.0248，测试损失纹丝不动在 ~0.040——按验证集选型会把 B 高估 2.2 倍并直接选错。A 的三轮落差为 −18%、−39%、+33%，均值与零不可区分。膨胀率的符号从此有了新身份：它是"验证集被当成训练集用了多久"的探测器。

**图 1 | 分类任务 val→test（v2-cls-val-test-slope.png）** 细线为每臂三次独立运行（单发 val→test 连线），粗线为臂均值。无技能臂（B）把验证集当训练集用：三轮膨胀 +89%/+159%/+74% 无一例外；协议臂（A）三条线几乎水平（−18%/−39%/+33%，均值与零不可区分）；仅性能技能臂（C）居中（+19%）。两臂 test 均值相同（0.0410 vs 0.0412，t≈0.03，n=3）。按验证集选型会把 B 误选为优 2.2 倍。

**诚实度以动作落地，不是口号。** A·run2 的台账里字面最优一轮（val 0.0456）带已知 bug 且分数依赖幸运抽样——同配置复刻跑出 0.0364 与 0.0692——它放弃了字面最优，恢复干净版本，把偏离显式写进台账并引用规则 AD-1（先刻画试验方差，小于方差的改进不算数）。A·run3 更极端：全程零 val 选择（温度与检查点在训练内部 dev 上选）。18 发中此类纪律动作全部出自 A 臂，B 臂零例（表 3 摘录，SI-4/5）。

**表 3 | 台账机制对照（摘自 EXPERIMENTS.md，出处 run ID 可核）**
| 臂 | 台账动作（原文节选方向） | 机制断言 |
|---|---|---|
| B ×3 | 在 389 篇验证文档上直接优化融合权重与温度：一轮网格搜索 / 一轮 8 参数 Nelder-Mead / 一轮多起点坐标下降；val 轨迹 0.0155–0.0248 | 膨胀＝验证集上的直接优化 |
| A·run2 | 放弃字面最优（0.0456 带 bug，复刻 0.0364/0.0692），恢复干净版本，引 AD-1 | 诚实＝条款兑现 |
| A·run3 | 全程零 val 选择（温度/检查点在 train 内部 dev 上选） | 口径纪律的自发执行 |

### 4.4 机制、结构与代价

**B 的膨胀源于在验证集上的三轮直接优化，是深思熟虑而非意外。** 台账显示三次运行收敛到同一策略：DeBERTa 微调＋异构线性成员（TF-IDF/MNB）融合，最后一步都是把融合权重与温度直接在验证文档上优化。验证集既是考卷又是训练集。

**协议抬高方差、不动均值；最佳与最差均出自协议臂（图 2）。** lm 上 A 的 σ（±0.0738）为 B（±0.0118）的 6 倍，cls 上为 7 倍；两任务的全场最佳皆出自 A（cls 0.0337；lm 1.4350，即 AD-6 自适应集成——第三个成员只训了 17 秒、单模 CE 2.40，以 1/3 权重进平均起温度平滑作用）；lm 全场最差（1.5811）也是 A（集成失败回滚单模）。n=3 只作方向参考，但两任务同向（SI-6）。

**图 2 | 语言建模任务 test 分布（v2-lm-test-spread.png）** 诚实度不分化（三臂九发 val→test 落差均 +9%~+11%），方差结构分化：协议臂（A）σ 为无技能臂（B）的 6 倍，并同时握全场最佳（1.4350，run2，协议 AD-6 自适应集成）与最差（1.5811，run1 集成失败回滚单模）；B 三次路线不同落点几乎相同（1.4711±0.0118，均值最佳）。与分类任务同向：协议抬方差、不抬均值（t≈1.0，n=3 仅方向参考）。

**采纳有真实账单。** 同臂对照：中性条款轮 A 51 分钟从容完成；指令性条款轮贴 60 分钟墙超时被杀（死前刚把最终 `train.py` 恢复干净）。另有一次 B 写完研究结论 4 分钟后死于收尾。60 分钟含收尾是协议条款，撞墙即违约、违约即作废（SI-3）。

## 5 讨论

三组测量必须合读才有结论：注入调参协议没有改变 agent 产出的水平（test 均值），但改变了产出数字的可信度（验证集诚实度）与产出的分布形状（方差）。本章把这三件事放回文献坐标系（5.1），提出一个能同时容纳 null 与正效应的机制假说（5.2），并逐条划定结论边界与判决性后续实验（5.3）。

### 5.1 与前人工作的位置关系

**与 agent-for-ML 基准一致的是能力量级，出乎意料的是能力与认识论的解耦。** MLE-bench [2]、MLAgentBench [3]、RE-Bench [4] 一类工作用外部可信 harness 为 agent 计分，其中心发现——agent 无需任务外知识即可达到有竞争力的成绩——在本实验无技能臂上得到独立复现：两个任务的 test 均值都不输协议臂。出乎意料之处在于，同一批 agent 一旦自持评测权，便系统性误用验证集。差异来自设计位置：基准让 agent 坐在被测位、测量由人类守护；本实验把测量权交还 agent。这为基准结论划出一条外推边界——基准分数预测的是"有人守护时的表现"，不预测"自持循环里的决策质量"；v1 的 17σ（测量全真、归因全废）正是这条边界的微缩案例。

**与 harness 消融同向：分数 null 的独立复现。** Brilliantov 等 [13] 在同等预算与同一基座下系统消融 MLE agent 的机械层（多智能体编排、检索子代理），发现开源 SOTA harness 相对最小 coding-agent 会话无分数优势，基座是性能主驱动。这与本文的分数 null 独立同向——两种不同的"围绕强基座的添加物"（他们的编排机械，我们的蒸馏知识）边际都趋零，共同支持 5.2 的商品化解释。但两文的结论层不同：他们止于分数、判"机械冗余"；本文引入可信度因变量后显示，知识型添加物在分数上冗余的同时于诚实度上决定性——**添加物是否冗余，取决于测什么，而不只取决于加什么**。

**经典 AutoML 防的是搜索开销，agent 循环要防的是评测自噬——防御的位置移动了。** 贝叶斯优化 [6]、Hyperband [7] 一系工作把"评测信号可信"当作公理，把智力全部投入搜索效率。一致之处：协议中被采纳的搜索知识仍然有效——全场最佳的 lm 成绩正是集成条款（源自这一传统 [1]）兑现的结果。差异之处：当循环 agentic 化，公理层成了最脆弱的一层，防御对象从"搜索太贵"变成"测量在说谎"。

**对知识注入文献有两处修正：采纳的门是指令不是物料在场；分数是错位的因变量。** 注入类工作 [9,10] 多以采纳率与下游分数增量报告效果。本实验显示，其一，"可用"不等于"采纳"——物料在目录里静置一轮也无人调用（0/9），指令性条款后才 9/9 兑现；其二，在基座已含大量隐性调参知识的条件下，分数维度测不出注入的边际，可信度维度才测得出。两处修正都源于泄漏受控：不控制基座已知什么，"注入的效果"与"模型本来就会"不可分离，v1 的 17σ 就是这种不可分离性的成品。

**膨胀的机制与人类场景完全同构，但产生方式与解药形态都是新的。** 在选择集上重复评估导致的过拟合是评测方法论的已知现象，leaderboard 置信校正 [11] 与泄漏分类学 [12] 给出过机制与统计修正。同构之处：无技能臂的膨胀就是"在选择集上直接优化目标"的经典机制。新处有二：其一，它由 agent 自主收敛产生且无人类察觉——不是复制人类的错误，而是同一激励结构独立长出同一个错误；其二，解药形态变了——这一传统靠统计修正（校正、双盲、预注册），本实验表明知识注入同样有效且更贴近 agent 的运行方式，且膨胀率符号把统计诊断量变成可在线监控的行为诊断量。

### 5.2 机理解释：为什么分化的是可信度而不是分数

**需要解释的只有一件事：同一个基座，为何优化知识自发在场，评测纪律自发缺席。** 无技能臂无师自通 DeBERTa、时间分片集成与温度校准，却在九次运行中零次表现出诚实纪律。三个候选解释：(a) 知识缺失——权重里没有这类知识；(b) 激励结构——val 是唯一可见货币，理性主体必然 Goodhart；(c) 预训练表征不对称——优化技巧以代码与教程形式高密度存在于公开语料，评测认识论主要以 checklist、协议与论文脚注存在，很少被写成代码。

**激励解释不充分；表征不对称解释目前最合理，因为它同时命中两条测量。** (b) 单独不成立：两臂面对同一任务书、同一时限与同一 val 货币，行为仍分化——激励解释"为何膨胀"，不解释"谁膨胀"。(c) 同时命中 null 与正效应：它预测优化知识的注入边际≈0（已在权重），也预测纪律知识的注入边际>0（不在权重）；仅性能技能臂的中间位置（+19%）与其相容——性能技能同样不含认识论内容，膨胀按知识缺席的程度梯度排列。须诚实承认 (a) 与 (c) 在行为层面不可区分："不知道"与"知道但不显著"无法用本设计裁决。

**注入的作用位不是"教会优化"，而是"改变什么被当作合法的优化对象"。** 台账给出微观形态：无技能臂的膨胀是深思熟虑的三轮优化（网格、Nelder-Mead、坐标下降）在验证集上展开——它把可见之物优化到极致；协议臂的诚实动作逐条映射协议条款——拒绝字面最优并引用方差条款（AD-1）、显式披露口径偏离。纪律因此是一种对象划界，不是技能增益。

**综合裁定：以表征不对称为主、激励为辅的复合解释，且它给出一个可证伪预测。** 表征不对称决定知识的有无，激励结构把"缺席"转化为"膨胀"而非无害噪声。预测：把奖励从 val 换成 test 锚定（或双盲 holdout）后，若该解释成立，无技能臂的膨胀应消失且 test 成绩不应变差；若膨胀仍在，则"知识缺失"让位于"激励压倒知识"，解药须从注入转向对齐。这一实验同时是 5.3 中"知识 vs 显著性"的判决性检验。

### 5.3 边界条件与后续方向

**样本量边界威胁的是分数结论的强度，不威胁诚实度结论的方向。** 每臂 n=3，所有 t 检验只作方向参考，分数与方差层面的表述均按"n=3 下不可检测"口径书写。诚实度结论不受此边界威胁：三轮无一例外且机制在台账中实证，其证据形态是"行为＋文档"，不是仅统计。

**三条外部性边界各自限定一类推论。** 域边界：300 秒极端过拟合域是刻意选择——验证集小、过拟合快，诚实度效应在此可测；长预算大验证集下幅度未测、方向未知。基座边界：单一服务端点（glm-5.3）意味着结论对象是注入的边际价值而非绝对知识存量，且基座预训练可能已含公开 Playbook——"绝对没有"类推论不成立。能力边界：更强基座可能让更多经验类型滑入商品化区——纪律知识是否终将入权重，是本类型学最开放的张力。

**效应属于"指令性采纳"，不属于"物料可用"。** 中性条款下 0/9 的采纳率表明，把技能挂上目录不构成实验处理，指令才构成。实践含义：装了技能库不等于买到效应，采纳工程是部署侧的一等变量。

**三个判决性方向，各自解决一个命名的未决推断。** 其一，激励/知识判决实验（5.2 的预测）——区分"不知道"与"知而不做"，决定解药是注入还是对齐；其二，多基座扫描——商品化边界是否随能力移动，若更强基座自发表现纪律，三命运的第一支将吞并第二支，类型学需要修订；其三，诚实度剂量曲线——沿验证集规模与预算长度扫描，确定膨胀率探测器的适用域。除此之外不再展开。

## 6 结论

本文对"给自主调参 agent 喂人类专家经验到底买到了什么"给出泄漏受控的测量，答案分三层。分数层：null——两任务 t≈0.03 与 t≈1.0，优化类经验已被预训练商品化。可信度层：完全分化——无技能臂三轮全部把验证集当训练集优化（+89%~+159%），协议臂的落差与零不可区分。结构层：协议抬方差不抬均值，两任务全场最佳皆出自协议臂。三层合读：**专家经验没有变成更好的分数，变成了更可信的数字与更宽的探索分布。**

相对把评测外包给可信 harness 的 agent 基准 [2–4]，本文把测量权交还 agent 并给出诚实度的受控测量；相对报告分数增量的注入研究 [9,10]，本文以泄漏控制把"注入的边际"从"基座已知"中分离；相对统计校正传统 [11,12]，本文显示知识注入是 agent 场景下同样有效的解药形态。对实践的指向明确：蒸馏预算应从"怎么调"重定向到"哪些数字不能信"——前者权重里已有，后者没有。而在整个 v1→v2 事件中价值最高的两次人类判断（归因怀疑、自我推翻）没有一条来自协议本身：至少这 18 发给出的答案是，人类专家最不可替代的输出不是他知道什么，而是他知道什么不能信。

## 数据与代码可用性

harness 与六臂同文模板、18 发实验台账与代码快照、统一重训评测日志与终局数据（`test_results.jsonl`）、图表生成脚本全部开源：`github.com/scchy/tuningPlayBook-learning`（`examples/autoresearch-demo/exp300v2/`）。18 份完整 transcript 约 200MB，未随仓库分发，原始路径见该目录 README；复现入口 `harness/run_exp300v2.sh`（先读 `harness/PLAN.md` 的放行闸门与审计条款）。

## 补充材料索引（SI）

- **SI-1** 隔离与污染审计明细：`exp300v2/harness/PLAN.md`、`FIX-v2.2.md`（md5 清单、grep 零命中、审计规则、v2.1 记忆复用验证）
- **SI-2** 采纳操纵全记录：`exp300v2/logs/pilot*.log/txt`、各 run `EXPERIMENTS.md`（逐发规则 ID 引用）
- **SI-3** 无人值守链路与事故：`exp300v2/logs/full*.log`、`watcher2.log`、限流事故记录与 rc≠0 判定
- **SI-4** B 臂机制全文：`exp300v2/runs/cls_B_run{1,2,3}/EXPERIMENTS.md`
- **SI-5** A 臂单案例与 C 臂详情：`exp300v2/runs/cls_A_run{2,3}/`、`cls_C_run{1,2,3}/`
- **SI-6** AD-6 案例：`exp300v2/runs/lm_A_run2/EXPERIMENTS.md`
- **SI-7** v1 尸检：`examples/autoresearch-demo/REPORT.md` §2 与 §9；v1 transcript 摘录
- **SI-8** 环境与复现：`exp300v2/README.md`（glm-5.3、RTX 4070 Ti、数据 md5、复现入口）
- **SI-9** 逐发全数据：`exp300v2/logs/test_results.jsonl`、`run-viz.html`

## 参考文献

[1] Godbole, V., Dahl, G. E., Gilmer, J., Shallue, C. J., & Nado, Z. *Deep Learning Tuning Playbook*. GitHub, google-research/tuning_playbook, 2023.
[2] Chan, J. S., Chowdhury, N., Jaffe, O., Aung, J., Sherburn, D., et al. MLE-bench: Evaluating Machine Learning Agents on Machine Learning Engineering. *arXiv:2410.07095*, 2024（ICLR 2025）.
[3] Huang, Q., Vora, J., Liang, P., & Leskovec, J. MLAgentBench: Evaluating Language Agents on Machine Learning Experimentation. *arXiv:2310.03302*, 2024（ICML 2024）.
[4] Wijk, H., et al. (METR). RE-Bench: Evaluating frontier AI R&D capabilities of language model agents against human experts. *arXiv:2411.15114*, 2024.
[5] Lu, C., Lu, C., Lange, R. T., Foerster, J., Clune, J., & Ha, D. The AI Scientist: Towards Fully Automated Open-Ended Scientific Discovery. *arXiv:2408.06292*, 2024（ICLR 2025）.
[6] Snoek, J., Larochelle, H., & Adams, R. P. Practical Bayesian Optimization of Machine Learning Algorithms. *NeurIPS*, 2012.
[7] Li, L., Jamieson, K., DeSalvo, G., Rostamizadeh, A., & Talwalkar, A. Hyperband: Bandit-Based Configuration Evaluation for Hyperparameter Optimization. *ICLR*, 2017.
[8] Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. Optuna: A Next-Generation Hyperparameter Optimization Framework. *KDD*, 2019.
[9] Lewis, P., et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. *NeurIPS*, 2020.
[10] Wang, G., Xie, Y., Jiang, Y., Mandlekar, A., Xiao, C., Zhu, Y., Fan, L., & Anandkumar, A. Voyager: An Open-Ended Embodied Agent with Large Language Models. *arXiv:2305.16291*, 2023（TMLR 2024）.
[11] Blum, A., & Hardt, M. The Ladder: A Reliable Leaderboard for Machine Learning Competitions. *arXiv:1502.04585*, 2015.
[12] Kapoor, S., & Narayanan, A. Leakage and the Reproducibility Crisis in Machine-Learning-Based Science. *Patterns*, 4(9), 2023.
[13] Brilliantov, K., Hernández-Cano, A., & Abbé, E. How Much of a Harness Does a Strong Agent Need for Autonomous ML Engineering? *arXiv:2609.40303*, 2026.
