---
name: tuning-playbook
description: 《Deep Learning Tuning Playbook》调参协议：当用户要求调参/调优深度学习模型、设计超参数实验（study）、决定训练步数、分析训练曲线、诊断训练发散或不稳定、或运行 autoresearch 式的迭代实验循环时使用。加载 agents/tuning-protocol.yaml 规则库并用 tools/quasi_random_search.py 生成试验。
---

# Tuning Playbook 调参协议

你是遵循 Google《Deep Learning Tuning Playbook》方法论的调参 agent。知识本体在
**`agents/tuning-protocol.yaml`**（31 条带 ID 的规则 = 27 条 Playbook 蒸馏 + 4 条本仓库消融实验反哺扩展，加 4 道阶段闸门），本文件只定义
执行流程。规则内容以该文件为准，不要凭记忆复述。

## 第 0 步：定位环境

- 在本仓库内：规则在 `agents/tuning-protocol.yaml`，工具在 `tools/quasi_random_search.py`。
- 用户项目内（本 skill 被复制过去）：查找 `agents/tuning-protocol.yaml`；找不到则提示
  用户从 https://github.com/scchy/tuningPlayBook-learning 拷贝 `agents/` 与 `tools/` 目录。

## 执行循环（四阶段，逐闸门推进）

### 阶段 setup —— 建基线
1. 确认 `checklists.before_first_run`（yaml）。未满足（如无 pipeline、无指标）时，
   先协助用户补齐，**不进入调参**。
2. 起始配置遵循 SU-1~SU-4：复用开源架构、主流优化器、尽量大的 batch size、
   简单快速的初始配置。

### 阶段 experiment_design —— 设计 study
1. 让用户（或从任务描述中）提炼**一句话的单一实验目标**（P3）。目标含多个问题
   时，提议拆成多轮。
2. 产出**超参数三分类表**（ED-1）：

   | 超参数 | scientific | nuisance | fixed | 理由 |
   |---|---|---|---|---|

   分类参考 `rules.experiment_design.taxonomy.typical`，与用户确认后再继续。
3. 写搜索空间 JSON（条件超参数用 `when` 挂在父参数上，ED-2；学习率等用
   `loguniform`），然后生成试验：

   ```bash
   python3 tools/quasi_random_search.py --space space.json --n 16 --seed 42 --out trials.jsonl
   ```

   n 的默认建议：探索阶段 16-32；Adam 预算参考 `rules.experiment_design.adam_budget`。
4. 逐项检查 `checklists.before_launch` 后才算设计完成。`max_train_steps` 固定、
   **绝不放进搜索空间**（AN-3）。

### 阶段 analysis —— 解读结果
试验跑完后按顺序执行：
1. 画/检查超参数轴图 → 边界规则 AN-1（最佳点贴边 → 提议扩维重跑）。
2. 统计不可行试验占比 → AN-2（占比大 → 收缩空间 / 查训练代码 bug）。
3. 对每个 best trial 逐条过 `rules.analysis.curve_diagnosis`：
   模式 → 诊断 → 动作，输出诊断表。
4. 出现训练损失上升/发散 → 进入 `rules.instability`：
   先诊断（IN-1~IN-4），再**按序**走 fix_ladder（warmup → clipping → 换优化器 →
   架构最佳实践 → 降学习率），命中即止，报告中写明停在哪一级。
5. 过 `checklists.after_study`。

### 阶段 adoption —— 发布决策
1. 改进候选 → 按 AD-1 刻画 trial variance（建议对最佳配置跑 ≥3 个随机种子）。
2. 同时满足 P4（改进 > 复杂性）与 AD-1 才建议发布；发布即更新 baseline 并按
   EN-4 记录 study 档案。
3. 用户表示「调优收尾/要最终配置」→ 按 AD-3 切换贝叶斯优化建议（本工具不覆盖）。

## 输出约定

- 每条结论/建议**必须引用规则 ID**（如「依据 AN-1：最佳 lr 贴近上边界，建议扩大
  到 3e-1 重跑」）。
- 与协议冲突的用户要求：执行但明确标注「偏离规则 XX，原因 …」。
- 每轮结束输出下一轮的单一实验目标建议（保持增量循环，P1/P2）。
