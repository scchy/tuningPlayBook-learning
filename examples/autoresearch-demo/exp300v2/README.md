# exp300v2 — 三臂技能消融 v2（隔离重跑，n=3/臂）

> v1（`../cls300`、`../lm300`）存在双通道知识泄漏（仓库根 AGENTS.md 指针 +
> `.claude/skills` 向上解析），归因失效，全部结论作废。本目录是 2026-12-07 →
> 2026-12-09 的隔离重跑：同文模板 + 指令性条款 + 跨 run 记忆清除 + 污染审计 +
> 统一重训评测，每臂 n=3 次独立运行 × 2 任务 = 18 发，`ALL_DONE 2026-12-09 04:01`。

## 目录

环境：claude CLI 无头发射，实际服务模型 **glm-5.3**（与 v1 同端点，transcript 消息级
记录）；RTX 4070 Ti 12GB 独占、PyTorch 2.10.0+cu128；数据与 v1 相同（20NG 3894 篇
8:1:1 / tinyshakespeare 1,115,394 字符，md5 见 v1 `ENVIRONMENT.md`）。

| 路径 | 内容 |
|---|---|
| `harness/` | 编排脚本（`run_exp300v2.sh`、三个 watcher）、统一评测（`eval_te_{cls,lm}.py`）、`PLAN.md`（完整方案+审判记录）、`FIX-v2.2.md`（修复证据链）、`templates/`（六臂同文模板 r1–r6） |
| `logs/` | 18 发逐 run 日志、`test_results.jsonl`（18 行终局数据）、`full_final.txt`（收官快照）、pilot 审核记录、限流事故日志 |
| `runs/<task>_<arm>_run<N>/` | 每发的轻产物：`SUMMARY.md`、`EXPERIMENTS.md`（台账，含规则 ID 引用）、最终 `train.py`、`eval.log`（统一重训评测）、`result.json` |

## 终局数据（test_results.jsonl，统一重训评测口径）

| 任务 | 臂 | val mean±sd | test mean±sd | val→test |
|---|---|---|---|---|
| cls | A（协议+性能） | 0.0462±0.0077 | 0.0410±0.0116 | −11% |
| cls | B（无技能） | 0.0206±0.0047 | 0.0412±0.0016 | **+100%** |
| cls | C（仅性能） | 0.0446±0.0170 | 0.0530±0.0086 | +19% |
| lm | A | 1.3831±0.0551 | 1.5141±0.0738 | +9.5% |
| lm | B | 1.3390±0.0065 | 1.4711±0.0118 | +9.9% |
| lm | C | 1.3554±0.0272 | 1.4994±0.0442 | +10.6% |

headline：test 均值无显著差异（v1 的 17σ/22σ 系 n=1+泄漏的双重幻觉）；
分类任务上 B 的 val 虚低 100%（三轮 +89%/+159%/+74% 无一例外），A 的 val 无偏——
协议买到的是诚实的验证集。

## 与 v1 的差异（为什么重跑）

1. v1 隔离的只是技能自动触发；B/C 经 AGENTS.md 指针与仓库根技能目录实际读到了协议全文
   （transcript 实锤 `"Launching skill: tuning-playbook"`，四份台账引规则 ID）。
2. v1 每臂 n=1；v2 每臂 n=3 且逐发独立（发射前清 `~/.claude/projects/<cwd>` 记忆）。
3. v1 统一复测 5 次 = 同配置训练方差；v2 统一重训评测 = 重跑最终 `train.py` 一次、
   val/test 双评，agent 自报仅参考。
4. v1 的 program.md 不提技能物料；v2 六臂同文含指令性条款（先盘点、相关者先读取、
   台账按其规定执行）——中性条款下 A 两轮 0/0/0 不采纳，指令性条款后 9/9 兑现。

## 事故记录（logs/）

- 12-08 16:00 token plan 触发 5h 限额，两轮发射烧毁（`full_ratefail_1718.log`、
  `_rate_limit_incident_1610.log` 摘要在 harness PLAN §0）；17:57 恢复后断点续跑，
  7 个有效样本无损，最终 18/18。
- pilot 阶段两次 60min 撞墙（v2.2 B：写完结论 4min 后死于收尾；v2.3 A：死前已恢复
  最终 train.py）——rc≠0 一律作废，协议口径见 `harness/PLAN.md`。

## 完整 attempts（含失败尝试与全部 transcript）

18 发的完整 attempts（每次运行的 transcript.jsonl、代码快照、基线日志）体量约
200MB，未随仓库分发；原始数据位于实验机 `/home/scc/sccWork/exp300v2-harness/runs/`。
复现：`harness/run_exp300v2.sh`（先读 `harness/PLAN.md` 的放行闸门与审计条款）。

图表生成：`../v2_figures.py`（数据内嵌，与 `logs/test_results.jsonl` 一致）。
