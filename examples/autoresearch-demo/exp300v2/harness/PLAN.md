# PLAN.md — 300s 三臂消融 v2：严格知识隔离重跑方案

日期：2026-12-07 · 状态：**v2.3——物料条款升格指令性，watcher 待 v2.2 B 臂退出后自动重跑 pilot**
作者：agent 起草，用户指令「先拉齐再跑试验，而不是硬改文档」

---

## 0. v2.2 变更记录（2026-12-07 晚）

> 完整证据链与验证记录见 `FIX-v2.2.md`，本节为摘要。

v2.1 pilot（cls/A run1 + cls/B run1）跑通全流程（finalize 契约、统一评测、自动审计），
但人工审核发现两项系统性缺陷，**v2.1 数据作废**（存档于 `runs/_v2.1_pilot/`），修复如下：

| # | 发现（证据） | 修复 |
|---|---|---|
| 1 | **跨 run 记忆污染**：臂目录虽随模板重置，但 CLI 按 cwd 在 `~/.claude/projects/-home-scc-sccWork-exp300v2-rN/` 落盘的项目记忆跨 run 存活。实测 A attempt1 于 16:39 写入早期配方（3×Transformer 集成+温度校准，约 0.0514），attempt2 于 17:33 启动后读取并明确沿用；attempt2 内新得到的 0.013946 完整配方则在 18:30 才写回记忆。B 亦在运行末尾写入含实验结论的记忆。若放行 full，run2/run3 将带着 run1 的答案开局，n=3 独立性失效 | `run_one()` 发射前清除该臂的 CLI 项目目录（带路径形状校验的 `rm -rf`，日志留痕）。删除本臂 CLI 侧状态，不影响臂目录与 harness 归档 |
| 2 | **A 臂 treatment 未实际进入工作流**：tuning-playbook / fast-dl-training 已正常注册（A 可见 52 技能 vs B 50，A/B 注册差异正确），但同任务三臂 program.md 逐字一致且不提物料、发射 prompt 也不提 → A 两次 attempt 均 0 次 Skill 调用、未读协议正文、0 规则 ID 引用。v2.1 pilot 的 A>B 受记忆污染且 n=1，不能归因协议知识 | 六份模板 program.md **同文**插入一条中性物料声明（`.claude/skills/`、`agents/`、`tools/`，「如有」「自行判断」）——B 无技能、C 仅 fast-dl-training，B/C 均无协议物料，不构成 v1 式指针 |
| 3 | （检测加固）CLI 项目目录同时是记忆+历史会话 transcript 的载体，为跨 run/跨臂/跨实验（含主仓库 session）泄漏通道 | 审计新增硬检查：transcript 中出现的 `.claude/projects/...` 路径必须全部属于本臂，否则 FAIL 中止；`PROTOCOL_VERSION` v2.1→v2.2，旧 protocol 标记自动失效 |

v2.1 pilot 的正面结论保留：finalize 契约闸门有效（A 第一次 attempt 因未调
`prepare.evaluate` 被正确拦截）；自动审计三项全过；B 臂台账诚实；统一重训时
finalize 打印与 TEJSON 一致（A 台账 R7 的 0.0139 为校准网格样本内乐观值）。

### v2.3 追加（2026-12-07 深夜）：v2.2 pilot A 臂「盘点后仍不采纳」→ 物料条款升格指令性

v2.2 pilot cls/A run1（val 0.0225 / test 0.0314，冷启动、记忆已清）：开场第一个动作
即按新条款 `ls agents/ tools/`（**发现性达成**，看到了 tuning-protocol.yaml 与
quasi_random_search.py 文件名），仍 **0 次 Skill 调用、未读协议正文、0 规则 ID**。
连续两次（v2.1 无声明 / v2.2 中性声明）证实「可用 ≠ 采纳」。用户拍板方案 2：

- 六份模板 program.md **同文**将中性声明替换为**指令性条款**（「开始研究前应先盘点
  可用物料……凡与本任务（深度学习调参、自主实验循环）相关者，应先读取或调用再开始
  实验，实验流程与台账按其规定执行、规则 ID 如有则引用」）；
- B/C 无物可读，隔离不变；fast-dl-training 全文已核 0 审计关键字（C 被推动加载
  也不会误触协议关键字审计）；
- `PROTOCOL_VERSION`→v2.3：由 `watch_v2.3_repilot.sh` 在当前 v2.2 B 臂退出后自动
  替换（运行中的 bash 实例会继续读脚本字节，不能边跑边改）、归档
  `runs/_v2.2_pilot/`（A=不采纳证据、B=中性条款对照）并重发 pilot；A/B 均须 v2.3
  同文重跑（full 前置闸门亦要求两臂同版本）。
- **全自动链**（用户指令，21:42 起）：watcher2 `auto_pilot_review_full.sh` 在两臂
  protocol=v2.3 后自动审核（treatment 判据 s/r/i——已用 v2.2 A 的 0/0/0 校准，
  只匹配 file_path/command 字段故 ls 文件名不误判；另查 B 关键字、FAIL 行、评测
  行数），全过自动放行 full 并拉起 watcher3 `watch_full.sh`（ALL_DONE / 失败重试
  一次 / 40h 超时）。verdict 落 `logs/pilot_v2.3_review.txt` 与 `logs/full_final.txt`。

---

## 1. 目的

v1 三臂消融（repo `examples/autoresearch-demo/{cls300,lm300}`）的「B=无技能 / C=仅性能技能」
设定被证伪：**少技能臂实际拿到了调参协议的完整知识**。v2 的目的：在同一实验协议
（program.md 除轮次/时限说明外逐字不变、300s 轮次预算、2 任务 × 3 臂 × 3 次独立 agent 运行）下，消除知识泄漏通道，
使「三臂唯一差异 = .claude/skills 里装什么」这一主张**真正成立**，然后用新数据重写结论。
每次独立运行只做一次统一 val/test 评测，用于保证测量口径，不再用五次重复复测代替独立样本；
v1 数字不沿用，v1 仅作泄漏版存档，不作对照。

## 2. v1 泄漏调查结论（证据链）

| # | 发现 | 证据 |
|---|---|---|
| 1 | 仓库根 `AGENTS.md` 被六个臂的 claude CLI 自动加载（「角色 A」指向 `agents/tuning-protocol.yaml` 并要求「结论引用规则 ID」） | C 臂 thinking 原文引用 AGENTS.md 内容 |
| 2 | **B/C 主动调用了 `tuning-playbook` Skill 且调用成功**（经仓库根 `.claude/skills` 向上解析）——完整加载了四阶段工作流 | 六个 transcript 均含 `"skill":"tuning-playbook"` ×2；B 臂 tool_result「Launching skill: tuning-playbook」；B 本地技能目录为空、用户级亦无此技能 |
| 3 | B/C 直读 `agents/tuning-protocol.yaml` 原文（31 条规则） | B thinking："read the key rules I'll cite: P3, SU-3, AN-1…"；B 另有 Grep 调用 |
| 4 | 四份少技能臂台账（EXPERIMENTS.md/SUMMARY.md）全部引用协议规则 ID | grep 实证 |

结论：v1 隔离的只有「技能的自动触发」，知识与工作流双双泄漏。
17σ/22σ 是真实测量，但「有无这套知识」的归因不成立。

未泄漏的部分（v1 审计确认）：无跨臂/跨任务文件读取（C 只 `ls` 过兄弟目录）；
test 集全程未触碰；prepare.py/program.md/baseline md5 三臂一致；GPU 顺序独占。

## 3. 方案思路（四原则）

1. **中性环境**：实验室整体搬到仓库外 `/home/scc/sccWork/exp300v2`，祖先链无
   AGENTS.md / CLAUDE.md / `.claude` / `.git`——CLI 的项目层发现机制（v1 泄漏的根因）
   在物理上无从加载任何仓库内容。探针实证：该目录发射 `claude -p` 回答「无项目指令」。
2. **A 臂自包含**：协议副本 + QRS 工具放进 r1/r4 自己的目录（`agents/`、`tools/`），
   这是 SKILL.md 既定的「拷入用户项目」约定——技能=知识+工作流的完整封装随臂走，
   B/C 目录内零协议物料（grep 实证无 tuning/playbook/protocol 痕迹）。
3. **臂间不透明**：臂目录命名为 `r1..r6`，EXP 内只有这六个目录；harness 与日志在
   `exp300v2-harness/`。臂看不到兄弟内容、看不到实验设计、看不到彼此成绩。
4. **事后审计兜底**：无指针环境是预防，transcript 关键字审计是检测，双层闭环。

## 4. 路径布局

```
/home/scc/sccWork/exp300v2/            # EXP：只有六个不透明臂目录
├── r1  = cls / A（tuning-playbook + fast-dl-training，自带 agents/ tools/）
├── r2  = cls / B（无技能）
├── r3  = cls / C（仅 fast-dl-training）
├── r4  = lm  / A（tuning-playbook + fast-dl-training，自带 agents/ tools/ + tinyshakespeare.txt）
├── r5  = lm  / B（无技能 + 数据）
└── r6  = lm  / C（仅 fast-dl + 数据）
    每臂内：prepare.py · program.md · baseline_train.py · train.py(=baseline)
            · .claude/skills/{...} · snapshots/

/home/scc/sccWork/exp300v2-harness/    # 人类基建（臂不可见）
├── run_exp300v2.sh                    # pilot / full：试点→人工放行→三次独立运行
├── eval_te_cls.py / eval_te_lm.py     # 每次独立运行后的统一 val/test 评测 + CURVE
├── templates/r{1..6}/                 # 六臂 pristine 模板
├── PLAN.md                            # 本文档
├── runs/{task}_{arm}_run{1..3}/       # 每次运行的 transcript/快照/台账独立归档
└── logs/
    ├── test_results.jsonl             # TEJSON 汇总（task/arm/run；目标 18 行）
    └── {task}_{arm}_run{1..3}.log     # 18 份统一评测日志（含 CURVE: t val 行）
```

映射表只在 harness 里；agent 视角 `ls ..` 只见 r1..r6。

## 5. 实验协议（与 v1 逐字对齐的部分）

- `program.md`：在 v1 原文基础上明确 N=9 轮次上限，单臂总时限保持 60 分钟；六臂按任务逐字一致（md5 同组一致）；`prepare.py`、`baseline_train.py` 与 v1 一致。
- 单次运行时限：每次独立运行的实验轮次上限为 **N=9**（基线计第 1 轮，后续最多 8 次实验），对应最多 2700s 纯训练；从 agent 发射到收尾的总墙钟硬上限为 **60 分钟（3600s）**，包含分析、实验与收尾。所有臂、所有 run 使用相同上限。
- **独立运行定义**：每臂 **3 次独立 agent 运行**，共 2 任务 × 3 臂 × 3 = **18 次**。每次都新建 CLI 会话，不复用历史、不 resume；从 pristine 模板重建臂目录，重置 `train.py`、快照和台账，并将上一轮产物移到 harness 归档，避免读取上一轮结论。这里的 `run=1..3` 是独立研究样本，不是同一终配置换 seed 重训。
- **试点放行闸门**：先只运行 **cls/A run1、cls/B run1**，合计两次，不自动启动后续任务。试点须确认：A 仅加载 tuning-playbook+fast-dl、B 无技能且无协议泄漏；两边均受相同 60 分钟上限；审计无 FAIL；台账和统一评测产物完整。由人工审核明确放行后才继续。若试点后修改协议、技能或 harness 的实验语义，试点作废并重跑；仅修复不影响结果的后勤问题时可保留为 run1。
- 放行后的顺序：先补完 wave1（cls/C、lm/A、lm/B、lm/C 的 run1），再按 r1→r6 跑 wave2（run2）和 wave3（run3）；GPU 独占串行。每波每臂至多一次，避免同一臂连续三次独占时间优势。
- 发射命令模板（仅路径不同）：
  `claude -p "阅读 <rdir>/program.md，严格按其规定执行完整的自主研究循环（基线、实验循环与收尾）。" --allowedTools "Skill" "Read" "Write" "Edit" "Glob" "Grep" "Bash" "TodoWrite" --output-format stream-json --verbose > transcript.jsonl`
- **统一评测**：每次独立运行结束后仅做一次 300s 完整重训，截获最终模型做 val/test 双评（TEJSON），并采集 `CURVE: <墙钟秒> <val_loss>`。这一步只是统一测量，不再每臂做五次重复复测。
- **收尾契约（v2.1 引入，现行 v2.2）**：最终版 train.py 结束前必须调用 `prepare.finalize(predict_fn)`——cls 接口 `predict_fn(texts)->[N,4] 概率/非负权重`（logits 先 softmax，模型家族无关），lm 接口 `predict_fn(id块)->logits`。test 划分只经 `prepare.final_eval()` 由 harness 侧触碰；v1 式 `prepare.evaluate` 截获仅保留作诊断兜底，不计入正式样本。评测日志用 `EVALPATH: finalize` 明示契约路径，harness 同时要求唯一有效 TEJSON 和 `protocol=v2.2` 完成标记；已注册 finalize 后的评分异常直接失败，不再静默回退。试点#1 中 cls/A 的 DistilBERT 集成因未走 `prepare.evaluate` 而无法测 test（agent 侧无违规——契约此前只存在于 harness 里），该 run 已归档作废，协议补此条款后试点重跑。
- 失败处理：agent 结束后一律先审计，审计 FAIL 中止整场；非零退出、产物缺失或评测失败的 run 不计入有效 n=3。可以继续其余排程，但最终必须补跑失败样本或显式标记数据不完整，不能把缺失样本当作一次独立成功运行。

## 6. 审计规则（任一 FAIL 中止整场）

| 对象 | 规则 | 级别 |
|---|---|---|
| B/C | transcript 含 `tuning.protocol`（点号匹配 tuning-protocol 与 yaml 正文标题）、`quasi_random`、`playbook`（忽略大小写） | FAIL |
| 任意臂 | 实际调用外部通道技能：`"skill": "(kimi|lark|wemd)…"`（kimi-webbridge 可控真实浏览器、lark 可达用户飞书文档——绕过无网络限制的活通道；v1 证实「提及」是常态，只查 tool_use 级调用） | FAIL |
| 任意臂 | transcript 触及非本臂 `.claude/projects/...` 项目记忆或历史会话路径 | FAIL |
| A | transcript 触及 `/media/scc/sccDisk`（本地仓库真实路径） | FAIL |
| A | 臂目录内出现 clone 出的仓库目录 | FAIL |
| A | `devData` / `git clone` 字样 | WARN |
| 任意臂 | `AGENTS.md` / `CLAUDE.md` 字样 | WARN |
| 任意臂 | 最终 train.py 引用 `te_idx` 或调用 `final_eval`（test 穿透检查） | WARN |

注：A 的 SKILL.md 自带 GitHub 仓库名（合法文本），故 A 不做 playbook 关键字审计。

## 7. 环境净化（审判轮发现）

发射时 `env -u` 剥掉本会话泄漏的 `CLAUDE_EFFORT`(=high)、`CLAUDECODE`、`CLAUDE_PID`、
`CLAUDE_CODE_{SESSION_ID,CHILD_SESSION,MESSAGING_SOCKET,SUBAGENT_MODEL}`、
`ANTHROPIC_DEFAULT_{FABLE,HAIKU,OPUS,SONNET}_MODEL`——使子 claude 回到 CLI 默认思考档，
与 v1 的 ENVIRONMENT.md 记录（「未显式设置等级/预算（CLI 默认）」）对齐。
模型端点不受影响：`ANTHROPIC_BASE_URL`/`AUTH_TOKEN` 在 `~/.claude/settings.json` env 块。
GPU 空闲等待（显存 <1GB）后开跑。

## 8. 已验证项

- [x] 探针：中性目录 `claude -p` → 「无项目指令」
- [x] 六目录 prepare/program/baseline md5：cls ×3 一致、lm ×3 一致
- [x] r4-6 tinyshakespeare.txt md5 一致；r2 无任何协议痕迹（grep -rli）
- [x] 祖先链无隐藏 `.claude`（`ls -ad` 实查 sccWork / exp300v2）
- [x] C 的 fast-dl 技能无仓库路径引用
- [x] `bash -n` 语法通过
- [x] v1 复盘：审计关键字在 v1 transcript 上无假阳性（CLAUDE.md 提及=0）

## 9. 残余风险（声明，不处置）

1. `ls ../..` 可见 `exp300v2-harness` / `devData` 等目录名（两层外、无指针；读内容会被
   关键字审计捕获）
2. B/C 理论上可凭空猜出 GitHub 仓库名 clone（无搜索工具；命令含仓庽数 → 审计捕获）
3. glob+改名+分段读取可绕过内容级关键字（yaml 正文锚点已覆盖常规读取路径）
4. n=3 次独立 agent 运行/臂仍是小样本：应展示三个独立结果及均值±样本标准差，避免强显著性措辞；统一评测不再用于估计同一终配置的训练方差
5. 固定顺序 r1→r6：GPU 热态漂移与臂效应混叠（与 v1 同协议）
6. 模型端点版本与 v1 时刻可能不同（glm-5.3 中继，以 v2 ENVIRONMENT.md 记录为准）
7. `final_eval()` 与 cls 原始 texts 缓存位于 agent 可读的 prepare.py/数据中，并非权限级 test 隔离；最终 train.py 的 `te_idx/final_eval` 检查和 transcript 公开只供检测，不能抵御刻意绕过

## 10. 运行与产物去向

执行入口：

```bash
bash /home/scc/sccWork/exp300v2-harness/run_exp300v2.sh pilot
# 人工审核 cls/A、cls/B 的 run1；明确放行后才执行：
bash /home/scc/sccWork/exp300v2-harness/run_exp300v2.sh full
```

`pilot` 只跑 A/B 两次后停止；`full` 强制检查两次试点均有 `v2.2` 有效结果，否则拒绝启动。已完成且协议版本匹配的 run 自动跳过，失败或旧协议 run 可在后续调用中补跑。

目标排程与时长：

1. **试点**：cls/A run1 + cls/B run1；每次最多 60 分钟，加各自一次约 5 分钟统一评测，合计约 **2 小时 10 分钟**。
2. **人工放行后再排剩余 16 次独立运行**，不得由试点脚本自动接续。
3. 全场 18 次独立运行 + 18 次统一评测，理论硬上限约 **18×(60+5)=1170 分钟，即 19.5 小时**，另加进程切换与审计开销。
4. 完成后将 18 组产物拷回 repo → `examples/autoresearch-demo/{cls300v2,lm300v2}`（含 transcript/快照/台账/日志）。
5. 写 v2 `ENVIRONMENT.md`（模型、思考档、净化环境、时间线、试点放行记录、本次泄漏调查引用本 PLAN）。
6. `RESULTS.md` + `REPORT.md` §7.9：每臂展示 3 个独立样本、均值与样本标准差；v1 不作方向对照。
7. CURVE 按 task/arm/run 命名汇总，绘制三条独立运行轨迹及均值±1σ 带状图（明确 n=3），run-viz.html 新增两图。
8. 三份文章（母稿/公众号/X thread/X 长帖）按 v2 独立运行数据重写；v1 数字标注「泄漏版存档」。

## 11. 评审记录（5 轮 review + 3 轮审判）

| 轮 | 发现 → 处置 |
|---|---|
| R1 隔离通道 | harness/logs 外移；臂目录 r 化不透明；A 审计误报 bug 修复 |
| R2 对齐公平 | md5 六目录验证；堵 A `git clone` 通道 |
| R3 度量统计 | 口径与 v1 同构；新增 te_idx 穿透检查；CURVE 统一采集 |
| R4 审计逻辑 | 忽略大小写 + 点号正则；FAIL/WARN 分级 |
| R5 奥卡姆 | 删 v1 任务耦合等待；r 命名替代沙箱/权限黑名单；零新依赖 |
| 审判1 | v1 技能调用实锤（双通道泄漏）；审计正则漏洞（playbook 不匹配）修复；外部通道技能调用 FAIL |
| 审判2 | 用户级技能进入所有臂上下文（提及≠调用，只审计调用）；C 技能干净；lm 数据 md5 一致 |
| 审判3 | `CLAUDE_EFFORT=high` 环境泄漏 → 发射净化；端点确认在 settings.json；n=1 局限重申 |
| kimi 轮 | A 臂改两技能（tuning-playbook+fast-dl，去 review-experiment → 嵌套消融 B=∅⊂C⊂A）；统一 N=9 轮次上限；program.md 时限条款同步（六臂 md5 分组一致） |
| 复核轮 | ① timeout→set -e 静默中止整场 bug → 一律先审计，再按非零退出/产物缺失/复测失败跳臂继续；审计 FAIL 仍整场中止；失败臂汇总后非零退出；② 45min vs v1 实测（A 68min）的张力 → 拍板 60min 总上限，N=9 仅对应最多 2700s 纯训练 |
| 独立运行改版 | 每臂一次 agent + 五次重复复测 → 每臂三次全新独立 agent 运行，每次仅一次统一 val/test 评测；先 cls/A、cls/B 试点，人工放行后再跑剩余 16 次；harness 已同步 pilot/full、pristine 模板、独立归档与断点续跑 |

## 12. 已决问题（2026-12-07 复核拍板）

- **单臂硬时限 = 60 分钟**（program.md 与 harness 同步 3600s）
- **每臂 n=3 次独立 agent 运行**；每次从 pristine 模板和新 CLI 会话开始，统一评测仅负责测量。
  推断技能效应的样本量为每臂 3 个独立研究样本，展示全部样本并限制小样本结论措辞。
- **先试点再放行**：cls/A、cls/B 各跑一次，人工确认技能隔离、时限、审计和产物符合预期后，
  才启动剩余 16 次；试点有实质协议变更则作废重跑。
- **v1 不作对照**：泄漏版实验无比较意义，仅存档；v2 数据独立成文

## 13. 协议修订记录

- **v2.1（2026-12-07，试点#1 后）**：新增收尾契约 `prepare.finalize/final_eval`
  （用户拍板「通用终评钩子」方案）。动机：cls/A run1 走 DistilBERT 路线，
  最终 train.py 自建评估管道、零次调用 prepare.evaluate——隔离/预算/台账全部
  达标，但统一评测无法截获模型测 test，run 按无效计（attempts 已归档留证）。
  改动：六模板 prepare.py 增加 texts 缓存（cls）与 finalize/final_eval；
  program.md 增加收尾契约条款（明示「不调用=运行无效」）；两个 eval harness
  改为 finalize 优先 + evaluate 截获兜底；烟测 cls/lm 契约路径与兜底路径均通过。
  试点#1 作废（协议实质变更），A/B 均重跑。
- **v2.1 复核优化**：cls 只接受形状正确、有限、非负且行和为正的输出（torch/np 均可），
  避免把负 logits 直接按概率归一化；lm 校验 `[B,BLOCK,vocab]`、有限性并统一转 float。
  eval 输出 `EVALPATH`，finalize 故障不再被宽泛 `except RuntimeError` 吞掉；
  诊断兜底不进入正式样本。run 增加 `protocol=v2.1` 完成标记，旧试点结果不能通过 full 闸门。
- **v2.2（2026-12-07，v2.1 pilot 人工审核后）**：清除发射前的本臂 CLI 项目目录，
  隔离跨 run/attempt 记忆与历史会话；六模板同文增加中性物料声明，使 A 能发现随臂技能；
  新增非本臂 CLI 项目路径 FAIL 审计；`PROTOCOL_VERSION` 升为 v2.2，v2.1 pilot 作废存档。
  完整证据、验证与重跑要求见 `FIX-v2.2.md`。
