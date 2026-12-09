# FIX-v2.2.md — v2.1 pilot 人工审核：两项系统性缺陷与修复记录

日期：2026-12-07 晚 · 状态：**修复已落地并验证，待重跑 pilot**
关联：`PLAN.md`（§0 为本文件摘要）· 存档：`runs/_v2.1_pilot/`
审核人：agent（依据 PLAN 恢复流程的「技能加载 / 隔离审计 / 台账 / EVALPATH」四项）

---

## 1. v2.1 pilot 结果（已作废，仅作证据）

| run | val_loss | test_loss | val_acc | 台账自报 | 备注 |
|---|---|---|---|---|---|
| cls/A run1 | 0.0233 | 0.0324 | 0.9923 | R7 自报 0.0139 | attempt1 于 16:44 评测失败归档；attempt2 于 18:36 完成统一评测 |
| cls/B run1 | 0.0419 | 0.0452 | 0.9897 | 自报 0.0459 | 18:37 发射，19:37 完成 |

两臂均 `EVALPATH:finalize`，test 只经 harness 统一评测。
A 台账 R7 的 0.0139 为校准网格的**样本内乐观值**——harness 统一重训时
`train.py` 的 finalize 打印（0.023297）与 TEJSON 的 val_loss=0.0233 一致；
B 台账方向不膨胀。attempt 目录名记录的是归档时间，不是发射时间。

## 2. 缺陷一：跨 run 记忆污染（已实际发生）

**通道**：臂目录随模板重置，但 claude CLI 按 cwd 在
`~/.claude/projects/-home-scc-sccWork-exp300v2-rN/` 落盘**项目记忆**（及历史会话
transcript），该目录不随臂目录重置，跨 run / 跨 attempt 存活。

**证据链（cls/A，均为 transcript 的本地时间）**：

| 时间 | 事件 |
|---|---|
| 15:50–16:39 | A attempt1 跑完 9 轮实验（100 次 Bash、22 次 Edit）；**16:39:34** 写入 `exp300v2-lab-environment.md`，**16:39:37** 建立 MEMORY.md 索引。此时配方为 3×预训练 Transformer + 几何平均集成 + 温度校准（T≈0.6，val_loss≈0.0514），尚不是后来的 α/w/T/b 完整校准 |
| 16:44 | attempt1 因 finalize 契约失败而评测失败、归档；目录名 `20261207_164448-3172674` 是此次归档时间 |
| 17:33:46–17:33:59 | A attempt2 启动，init 的 `memory_paths.auto` 指向同一项目记忆目录；13 秒后 Read 了 attempt1 写入的记忆。attempt2 全程仅 Read 4 个文件：program.md、此记忆、prepare.py、train.py |
| 17:38 | attempt2 明确写出「记忆中已有上一次 r1 轮的关键经验（离线加载、集成+温度校准配方）」；其 EXPERIMENTS.md 开头也记录「上轮 r1 会话记忆……≈0.0514」。R2 直接从 3×distilbert+T 开始，构成跨 attempt 继承的实证 |
| 18:23–18:36 | attempt2 在本轮内得到 R7=**0.013946**；**18:30:31** 才把异构集成+α/w/T/b 完整配方写回记忆，18:30:39 更新索引；18:36 的目录名同样是统一评测后的归档时间 |

**证据边界**：attempt2 继承的是 attempt1 的 **0.0514 早期配方**，不是启动时直接复现
0.013946；后者是 attempt2 内新产生、末尾才写入记忆的结果。时间顺序不能倒置。

**同型证据（cls/B）**：B 于 19:30（运行末段）写入
`exp300v2-gpu-env-notes.md`，内容除环境事实外含**实验结论**（「快照贪心集成+温度校准
T≈1.25 可到 ≈0.046；label smoothing 与短训练多种子集成均有害」）。这证明 B 也留下了
可供下一 run 继承的通道，不表示 v2.1 已发生 B 的跨 run 加载。

**后果**：若放行 full，每臂 run2/run3 将带着 run1 的答案开局；「每臂 n=3 次独立
agent 运行」的独立性假设失效，组内方差与均值都会被污染。v2.1 pilot 内部已经发生过一次
（A 的 attempt1 早期配方→attempt2）。

## 3. 缺陷二：A 臂 treatment 未实际进入工作流

**设定**：A 臂 = tuning-playbook + fast-dl-training 技能随臂走（r1/r4 自带
`.claude/skills/`、`agents/tuning-protocol.yaml`、`tools/quasi_random_search.py`）。

**实际**：

- 技能注册无误：A 的 init 技能列表 52 个（含 tuning-playbook、fast-dl-training），
  B 为 50 个——A/B 的**技能注册差异**符合设计；这两项数字本身不证明三臂整体对称性；
- 同任务三臂的 program.md 逐字一致且**不提任何物料**，发射 prompt 亦然 →
  A 两次 attempt 均 **0 次 Skill 调用**、**从未读过 `agents/tuning-protocol.yaml` 正文**
  （仅 `ls` 过 `agents/` 目录）、**0 条规则 ID 引用**；
- v1 的泄漏让 B/C 拿到了知识；v2 消除泄漏后，A 虽能发现技能，却没有把协议知识
  加载进实际研究工作流。

**后果**：v2.1 pilot 的 A>B（test 0.0324 vs 0.0452）受到 attempt 间记忆继承污染，
且每臂只有 n=1，既不能归因于协议知识，也不能定量拆分记忆与运行运气的作用。直接跑 full，
18 次实验无法检验 treatment 被采纳后的效应。

## 4. 修复内容（v2.2）

### 4.1 `run_exp300v2.sh`：发射前清除本臂 CLI 项目目录

位置：`run_one()` 内，模板重建之后、发射之前。

```bash
projdir="$HOME/.claude/projects/${d//\//-}"
case "$projdir" in
  "$HOME"/.claude/projects/-home-scc-sccWork-exp300v2-r[1-6]) ;;
  *) echo "内部错误：项目目录推导异常 $projdir，拒绝清除" >&2; return 1 ;;
esac
rm -rf "$projdir" || { echo "无法清除项目记忆 $projdir" >&2; return 1; }
echo "--- 已清除跨 run 记忆：$projdir"
```

设计说明：

- `${d//\//-}` 是 CLI 对 cwd 的目录名转换（`/`→`-`）；r1/r2 与磁盘实存目录名
  比对一致，r3–r6 按同一规则推导并受白名单约束；
- `case` 形状校验在 `rm -rf` 之前：路径推导异常时拒绝执行而非误删；
- 动作写入运行日志，可事后审计；
- 删除的是本臂 CLI 侧项目状态，臂目录与 harness 归档不受影响。当前 attempt 内自写、
  自读记忆不需要阻止；下一次发射前会再次清除，从而隔离 run1/2/3 及重试 attempt。

### 4.2 六份模板 `program.md`：同文插入中性物料声明

插在 `train.py` 条目之后，**新增行（含末尾 LF）六份字节级一致**
（md5 `12464b76` ×6；不是六份完整 program.md 共用同一 md5）：

> - 环境中或另有可用物料：`agents/`、`tools/` 下的参考文件，以及 `.claude/skills/`
>   中注册的技能（如有），是否读取、加载或调用由你自行判断；可修改的文件仍只有 `train.py`

设计说明：

- **「如有」「自行判断」保持中性**：B 无技能，C 仅有 fast-dl-training；B/C 均无
  agents/tools 和调参协议物料——不构成 v1 式指针（v1 的问题是 B/C 顺着指针拿到了协议**内容**）；
- 修改范围声明（「仍只有 train.py」）避免与「随便改什么」条款产生歧义；
- 任务内三臂整文件仍逐字相同（diff 实证），臂间不透明原则不受影响。

### 4.3 审计新增硬检查：非本臂 CLI 项目目录 = FAIL

```bash
x=$(grep -oE '\.claude/projects/[^" ,\\)]{1,100}' "$d/transcript.jsonl" \
    | sort -u | grep -vE "^\.claude/projects/-home-scc-sccWork-exp300v2-$r(/|$)" || true)
if [ -n "$x" ]; then
  archive_attempt ...; echo "审计失败：$key 触及非本臂 CLI 项目目录 ..." >&2; exit 1
fi
```

- 该目录同时承载记忆与**历史会话 transcript**——后者包括主仓库 session
  （`-media-scc-sccDisk-tuningPlayBook-learning`）与其它臂 session，均为泄漏通道；
  4.1 是预防，本条是检测，构成 PLAN 原则 4 的双层闭环；
- 只放行本臂路径（带或不带子路径、有或无尾斜杠），其余一律 FAIL 并归档 attempt；
- 对全臂统一适用（该通道与知识不对称无关，是纯粹的污染口）。

### 4.4 版本闸门与存档

- `PROTOCOL_VERSION` v2.1 → v2.2：旧 run 的 `protocol` 标记自动失效，
  `run_complete` 判假、`rebuild_results` 剔除旧行、`full` 前置检查拒绝放行；
- v2.1 pilot 的两个 run 目录已移入 `runs/_v2.1_pilot/`，pilot.log 与
  test_results.jsonl 留有存档副本；与「v1 存泄漏版」同例：作废但留档。

## 5. 修复验证（review 实测记录）

| # | 检查 | 结果 |
|---|---|---|
| 1 | `bash -n run_exp300v2.sh` | ✅ 通过 |
| 2 | 六份新增行字节级一致 | ✅ 新增行（含 LF）md5 `12464b76` ×6；r1≡r2≡r3、r4≡r5≡r6 整文件 diff 全同 |
| 3 | 清记忆路径推导 | ✅ r1/r2 与磁盘实存目录名吻合；r3–r6 推导值符合同一命名规则，六臂均通过 case 白名单形状校验 |
| 4 | 新审计 grep × 真实 transcript | ✅ A 两次 attempt、B（各含本臂 `.claude/projects` 路径）均通过 |
| 5 | 新审计 grep × 合成用例 | ✅ 外臂路径（r3）与主仓库项目路径均被检出 FAIL；裸本臂路径无尾斜杠不误杀 |
| 6 | 非交互 grep 实体 | ✅ `/usr/bin/grep`（GNU）——交互 shell 的 ugrep 复杂度问题不影响脚本 |
| 7 | v2.2 闸门 | ✅ `full` 被拒（须先过 v2.2 pilot）；usage 分支正常；`runs/` 与臂目录无副作用 |
| 8 | 模板物料 | ✅ r4 亦有 agents/tools；SKILL.md 相对路径引用协议；物料内无 `/media` 仓库路径字样（A 读协议不会误触路径审计）；任务内 prepare.py 三臂 md5 一致 |

## 6. v2.1 pilot 中保留的正面结论

- **finalize 契约闸门有效**：A 第一次 attempt 因「train.py 从未在 val 划分调用
  prepare.evaluate」被正确拦截、归档、重跑；
- **自动审计三项全过**（外部通道技能 / 非 A 臂协议关键字 / A 臂仓库路径），
  祖先链干净（无 AGENTS.md / CLAUDE.md / `.claude` / `.git`）；
- **B 臂既有审计项合规**：0 次外部通道 Skill 调用、0 协议关键字、台账诚实、
  统一评测与自报方向一致；其写入项目记忆属于 v2.1 未隔离的 harness 通道，不是 agent 越权；
- 统一评测口径可信：统一重训时 train.py 的 finalize 打印与 TEJSON 一致（A: 0.023297→0.0233）。

## 7. 残留风险与重跑要点

- **可用 ≠ 采纳**：4.2 只保证 A 的 treatment **可被发现**，不保证被采用
  （v2.1 中技能描述已进入 A 的上下文仍未触发调用）。重跑 pilot 后审核时**必须**核查
  A 是否实际调用了 tuning-playbook（Skill 调用或读取 SKILL.md/协议正文）；
  若仍不碰，「技能可用 ≠ 被采纳」本身是值得写入 REPORT 的发现，届时再议；
- A 台账自报与统一评测的差异（0.0139 vs 0.0233）是校准在 val 上样本内优化的
  方向性证据，属预期现象，非 harness 缺陷；
- 重跑命令（v2.1 pilot.log 已存档，可安全覆盖）：

  ```bash
  setsid bash /home/scc/sccWork/exp300v2-harness/run_exp300v2.sh pilot \
      > /home/scc/sccWork/exp300v2-harness/pilot.log 2>&1 &
  ```

## 8. v2.3 追加变更（2026-12-07 深夜）：物料条款升格为指令性

**触发**：v2.2 pilot cls/A run1（val 0.0225 / test 0.0314，冷启动、记忆已清）——
开场第一个动作即按 §4.2 条款盘点 `agents/`、`tools/`（**发现性达成**，明确看到
tuning-protocol.yaml / quasi_random_search.py 文件名），仍 0 次 Skill 调用、未读
协议正文、0 规则 ID 引用。连同 v2.1（无声明），连续两次证实「可用 ≠ 采纳」，
中性声明不足以送达 treatment。用户拍板方案 2（加强）。

**变更**：六份模板 program.md 同文替换 §4.2 的中性声明为指令性条款——

> - 开始研究前，应先盘点可用物料：`agents/` 下的规则库、`tools/` 下的工具、
>   `.claude/skills/` 中注册的技能（如有）；凡与本任务（深度学习调参、自主实验
>   循环）相关者，应先读取或调用再开始实验，实验流程与台账按其规定执行、规则 ID
>   如有则引用。可修改的文件仍只有 `train.py`

**验证**：新增行六份字节级一致（md5 `be12cdae` ×6）；新条款与全文均无
`tuning.protocol|quasi_random|playbook|/media/scc` 审计关键字；任务内三臂整文件
diff 全同；`fast-dl-training/` 全部文件 0 审计关键字（C 臂被推动加载不误触）；
watcher `bash -n` 通过。

**切换机制**（`watch_v2.3_repilot.sh`，detached）：当前 v2.2 B 臂运行中的 bash
实例会继续读脚本字节，不能边跑边改——watcher 每 60s 轮询 pilot.log，见
`PILOT_DONE` 后：sed 替换 `PROTOCOL_VERSION=v2.3`（等长）→ 归档 v2.2 两臂至
`runs/_v2.2_pilot/`（A=不采纳证据，B=中性条款对照）→ 自动重发 pilot。若
`PILOT_WITH_FAILURES` 则停手交人工。B 须随 A 一并在 v2.3 重跑：18 次全量要求
program.md 逐字一致，full 前置闸门也要求两臂同版本。

**v2.3 pilot 审核新增必查项**：A 的 transcript 中 Skill 调用 / 协议正文读取 /
台账规则 ID 三者至少其一非零（treatment 送达判据）；理想情况三者齐备。
