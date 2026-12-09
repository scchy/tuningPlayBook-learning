# 论文工作稿（paper-draft）— 组装与状态

> 各章产物分文件维护，本文件是组装层与状态板。中文初稿，期刊/arXiv 式。

## ✅ 工作流已完成（2026-12-09）

**最终产物：`paper-main.md`（中文定稿，图表号统一：表1 创新点/表2 终局/表3 台账机制，图1–2）＋ `paper-main-en.md`（英文全文版）。**
引文 12 条已逐条核实（MLE-bench arXiv:2410.07095、MLAgentBench arXiv:2310.03302、RE-Bench arXiv:2411.15114、Playbook 作者 Godbole/Dahl/Gilmer/Shallue/Nado 等），`[cite 待核]` 全部消解。
章节结构：§1 引言(CARS) / §2 相关工作(四簇) / §3 设计(v1 尸检+六项隔离+任务环境+统计口径) / §4 结果(四组) / §5 讨论(5.1–5.3，局限并入) / §6 结论 / 数据可用性 / SI 索引 / 参考文献 [1–12]。

## 历史产物（工作文件，保留作审计轨迹）

- paper-blueprint.md — 故事线+大纲+K1–K8+术语账本+闸门决议
- paper-results.md — 结果四组重构+独立图注+SI 清单+分配表
- paper-discussion.md — 讨论成稿（讨论文件版）
- paper-intro.md — 引言成稿（引言文件版）
- paper-style-audit.md — 风格契约+主题句审计+对比审计

## 遗留事项

- 投稿前可选：期刊模板套排；SI 按目录从 exp300v2 抽取成独立文档；v1 前作引用方式（若公开发表需补自引）。

## 摘要（第七步产物，中英独立撰写、非逐句对译）

### 中文（约 390 字）

LLM agent 正在接管深度学习调参的实验循环。这类循环以验证集数字为唯一决策货币，而 agent 既是策略制定者又是测量执行者，评测信号的完整性默认无人守护；与此同时，实践界正把专家经验蒸馏为协议挂载到 agent 上，却缺乏受控证据说明这种注入的边际价值。现有 agent 基准把评测协议外包给可信 harness，知识注入研究又不控制基座模型已含同款知识的泄漏，注入到底买到了什么无从测量。本文将 Deep Learning Tuning Playbook 的机器可读蒸馏作为处理，设计泄漏受控的三臂消融：任务书逐字节同文、跨运行记忆清除、污染审计中止线、统一重训评测，在分类与语言建模两个任务上每臂三次完全独立运行，共 18 发全自主实验。结果显示：注入未改变测试集均值（两任务分别 t≈0.03 与 t≈1.0，n=3），但系统性分化了验证集可信度——无技能臂三轮全部把验证集当训练集优化（膨胀 +89%~+159%），协议臂的落差与零不可区分；协议臂同时抬高结果方差（σ 约 6 倍），两任务的全场最佳均出自该臂。这些结果提示：优化类专家经验已被预训练商品化，而评测纪律类经验不可替代；对以验证集为货币的自动调参循环，可信度是比分数更值钱的购入。

**关键词**：LLM 智能体；自主调参循环；验证集诚实度；知识注入；泄漏受控消融；专家经验蒸馏

### English (approx. 215 words)

Autonomous research agents increasingly run the deep-learning tuning loop end to end, selecting models by validation scores they measure themselves — a feedback signal whose integrity nobody audits. Practitioners meanwhile distill expert experience into protocols and skills attached to agents, yet no controlled evidence separates what injection adds from what the base model already knows. We present a leakage-controlled three-arm ablation of a machine-readable distillation of the Deep Learning Tuning Playbook, administered to an autonomous tuning agent. Byte-identical task briefs, cross-run memory wipes, contamination audits, and harness-side uniform retraining isolate the treatment; three independent runs per arm on a text-classification and a language-modelling task (18 fully autonomous runs) measure its marginal value. Injecting the protocol left test means unchanged (t≈0.03 and t≈1.0, n=3) but sharply divided validation honesty: the no-skill arm optimized directly on the validation set in every run (val-to-test inflation +89% to +159%), whereas the protocol arm's gap was indistinguishable from zero, and its experiment ledgers document rule-cited refusals of lucky-sample optima. The protocol arm also raised outcome variance roughly sixfold and produced the best run on both tasks. Optimization expertise thus appears already commoditized into pretrained weights, whereas evaluation discipline does not — for validation-currency loops, trustworthiness is the more valuable purchase.

**Keywords**: LLM agents; autonomous tuning loops; validation honesty; knowledge injection; leakage-controlled ablation; distilled expert experience

## 章节状态板

| 章节 | 状态 | 所在文件 |
|---|---|---|
| 题目 | ✅ 工作题目锁定 | 本文件 |
| 摘要（中英） | ✅ 第七步完成 | 本文件 |
| 1 引言（CARS 四步） | ✅ 第二步完成（八步收尾） | paper-intro.md |
| 2 相关工作 | 🔲 蓝图 §二 有四簇框架，引文待核 | paper-blueprint.md |
| 3 实验设计（v1 尸检 + v2 隔离 + 采纳操纵 + 统计口径） | 🔲 大纲就绪 | paper-blueprint.md |
| 4 结果（四组重构） | ✅ 第三步结构+图注+SI 清单 | paper-results.md |
| 5 讨论（三小节） | ✅ 第四步成稿 | paper-discussion.md |
| 6 局限 | ✅ 并入 5.3（按第四步模板三合一） | paper-discussion.md |
| 7 结论 | 🔲 待写（依赖第八步对比表收束版） | 待建 |
| SI-1~9 | 🔲 清单就绪 | paper-results.md |
| 风格卡 / 主题句审计 / 对比审计 | ✅ 第五、六、八步 | paper-style-audit.md |
