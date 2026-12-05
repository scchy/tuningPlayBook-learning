# Autoresearch 实验室：karpathy 式自主调参 + 三臂技能消融

一个仿 [karpathy/autoresearch](https://github.com/karpathy/autoresearch) 的真实运行记录：
`claude -p` 无头 agent 凭 `program.md`（人类写的研究组织代码）与技能，在固定 60s
墙钟预算下自主修改 `train.py` 调优 20 Newsgroups 文本分类，并做了**三臂技能消融**。

**先读 [`REPORT.md`](./REPORT.md)** —— 一页看懂三臂结果与「纪律 vs 自由」的权衡。

| 臂 | 技能 | 结果 | 产物 |
|---|---|---|---|
| A | tuning-playbook + fast-dl-training + review-experiment | 0.3043→0.0909（−70%，全程可归因）| `SUMMARY.md` `transcript.md` `snapshots/` `working/` |
| B | 无 | 自报 0.0317（集成系统，口径漂移）| `control/` |
| C | 仅 fast-dl-training | 0.0925→0.0625（机制级归因）| `fastdl/` |

- 可视化（浏览器本地打开）：`run-viz.html`（三臂指标对比）
- 交互流程图：`diagrams/autoresearch-loop.html`（archify 渲染）
- 复现 A 臂：`bash rerun.sh`（发射新的无头 agent）

## 实验室三件套

- `prepare.py` — 禁改：数据 / 固定划分 / 评估口径 / 60s 预算
- `train.py` — 实验对象（agent 唯一可改文件；当前 = A 臂最佳 exp005）
- `program.md` — 研究组织代码（含本次实验反哺的两阶段纪律与口径条款）

环境：RTX 4070 Ti · torch 2.10（`/home/scc/anaconda3/envs/LLM`）· 20ng 4 类 3894 篇。
