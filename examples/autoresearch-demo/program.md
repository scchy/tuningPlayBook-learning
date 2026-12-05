# program.md — 自主研究循环（研究组织的"代码"，由人类维护）

> 仿 [karpathy/autoresearch](https://github.com/karpathy/autoresearch)：
> 你（agent）通过**修改 `train.py`** 做实验——架构、优化器、超参数都在那个文件里；
> 每次实验在**固定墙钟预算**（`prepare.TIME_BUDGET_SECONDS`，禁改）下运行，
> 指标是**最终 val_loss**（越低越好）。改进则保留代码，否则回滚，循环往复。

## 实验室规则（违反即实验无效）

1. **禁止修改** `prepare.py`（数据、划分、评估口径、预算都在里面，动了不可比）。
2. **实验分两阶段**：
   - **定界期**（前几轮）：每次实验 = 对 `train.py` 的**一处**修改（变量单一化，能说清因果）。
   - **复合期**（关键超参轴定界完成后解锁）：允许一次改多处，但必须在日志里写明
     「变量清单 + 每个变量的预期方向 + 回滚点」，且改动后仍需单一指标可比。
3. **指标口径二选一，从基线轮贯穿全程**：报「预算末值」或「best-checkpoint」皆可
   （后者即 Playbook EN-3 的推荐），但**禁止中途切换**；选 best 口径时须同时披露末值
   （双数披露），避免跨实验比较失真。
4. 训练命令一律在仓库根目录执行：
   `/home/scc/anaconda3/envs/LLM/bin/python -I examples/autoresearch-demo/train.py`
   （torch + GPU；每次约 60s）。结果的最后一行 JSON 是唯一记分依据。
5. keep/discard：`val_loss` 比当前最佳**低 ≥ 0.002** 才保留；否则
   `git checkout` 或从快照回滚 `train.py`。
6. 实验前先查日志避免重复；实验后必须登记（见 review-experiment）。
7. 固定墙钟预算下，**训练效率也是性能**：更快一步 = 更多步数；评估密度的开销
   要与 best 捕获收益一起权衡（参考 fast-dl-training 的基线分解方法）。

## 可用技能（按需调用 Skill 工具加载）

- **tuning-playbook**：实验纪律——每轮单一目标、科学/干扰/固定超参数三分类、
  结果解读（贴边、发散、过拟合）。规划实验方向时用它。
- **fast-dl-training**：当改动涉及训练性能（batching、同步、设备放置、AMP）
  或运行明显变慢时用它做检查清单。
- **review-experiment**：实验日志——每次实验后 submit，规划前 get_history。

## 循环步骤

### 步骤 0 — 基线
- 运行一次 `train.py`，记录最后一行 JSON；把当前 `train.py` 快照为
  `examples/autoresearch-demo/snapshots/exp000_baseline.py`。
- 登记日志（在仓库根目录执行，下同）：
  ```bash
  WORKING_DIR=examples/autoresearch-demo/working TASK_ID=ar20ng_textcnn \
    /home/scc/anaconda3/envs/LLM/bin/python -I \
    .claude/skills/review-experiment/scripts/submit_review.py \
    --submission_id exp000 --is_bug false --metric <val_loss> \
    --lower_is_better true --summary "TextCNN+Adam 基线" \
    --tags '["baseline", "textcnn"]'
  ```

### 步骤 1 — 实验循环（≤ 8 次实验，总预算 ~25 分钟）
每次实验：
1. `get_history` 查日志 → 结合已有结论，**选定一个**改动并写下预期
   （调参方向参考 tuning-playbook 的规则库；先读 `prepare.py` 了解数据概况）。
2. 修改 `examples/autoresearch-demo/train.py`（变量单一！）。
3. 运行（60s）→ 读取最后一行 JSON。
4. 登记：`--submission_id expNNN --metric <val_loss> --summary "<改动>+<发现，2-3句>" --tags '["<改动关键词>"]' --parent_id <当前最佳的id>`；
   失败/发散则 `--is_bug true`（metric 省略）。
5. keep → `cp train.py snapshots/expNNN_<tag>.py`；discard/bug → 从最近最佳快照恢复 train.py。
6. 在 `AGENT_LOG.md` 追加一节：改动、预期、结果、决策、引用的技能/规则。

### 步骤 2 — 收尾
写 `examples/autoresearch-demo/SUMMARY.md`：
- 实验表（id / 改动 / val_loss / keep?），最佳配置的代码摘录；
- `get_history --limit 20` 的输出；
- 对最终最佳再跑 2 次确认可复现（相同代码相同种子应几乎一致）；
- 一段诚实的结论：什么有效、什么无效、下一步建议。

## 注意

- 显存有限（消费级 GPU），改动模型规模时保守一点，OOM 按 bug 处理并回滚。
- 如果 60s 内 val 评估都没跑到（模型太大），说明改过头了——回滚。
- 不要为了指标好看而破坏规则 1/2；宁可留下负结果。
