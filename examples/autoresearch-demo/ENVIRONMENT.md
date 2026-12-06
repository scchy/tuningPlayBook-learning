# ENVIRONMENT.md — 实验环境与复现元数据

> 本文件记录三臂技能消融实验（60s 系列 / 300s 系列）的全部基础信息。
> 复现实验前先核对本表；任何一项不符都可能改变结论的可比性。

## 1. 硬件与系统

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4070 Ti（12 GB，独占使用——三臂顺序执行） |
| 驱动 | 560.28.03 |
| CUDA（torch 运行时） | 12.8 |
| OS | Linux 6.8（Ubuntu，x86_64） |

## 2. 训练软件栈

| 项 | 值 |
|---|---|
| Python | 3.10.9（conda env `LLM`，绝对路径 `/home/scc/anaconda3/envs/LLM/bin/python`，运行一律 `-I` 隔离模式） |
| PyTorch | 2.10.0+cu128 |
| scikit-learn | 1.7.2（仅数据获取） |
| numpy | 2.2.6 |

## 3. Agent 运行时（无头实验主体）

| 项 | 值 |
|---|---|
| CLI | Claude Code **2.1.330** |
| 名义模型（session init 记录） | claude-opus-4-8 |
| **实际服务模型（消息级记录）** | **glm-5.3**（`served_by_anthropic: false`——CLI 经 GLM 中继端点服务；lm300/A 臂 transcript 中 302 条消息级 `model:"glm-5.3"`，8 条辅助记录 `claude-opus-4-8`，B/C 臂比例类似） |
| 扩展思考 | 开启（lm300/A transcript 含 87 个 thinking 块），**未显式设置等级/预算（CLI 默认）** |
| 发射命令模板 | `claude -p "阅读 <arm>/program.md，严格按其规定执行完整的自主研究循环（基线、实验循环与收尾）。" --allowedTools "Skill" "Read" "Write" "Edit" "Glob" "Grep" "Bash" "TodoWrite" --output-format stream-json --verbose > transcript.jsonl` |
| 工具白名单 | Skill / Read / Write / Edit / Glob / Grep / Bash / TodoWrite（无网络类工具） |

> ⚠️ 复现注意：agent 的实际服务模型由本机 CLI 端点配置决定，与 CLI 名义模型可能不同
> （本实验即如此）。复现时应以消息级 `model` 字段为准记录。

## 4. 数据集

### 任务一 · 文本分类（cls / cls300）

| 项 | 值 |
|---|---|
| 数据集 | 20 Newsgroups（sklearn `fetch_20newsgroups(subset="train")`，sklearn 1.7.2 内置副本） |
| 类别（4） | comp.graphics · rec.sport.baseball · sci.space · talk.politics.mideast |
| 文档数 | **3894** 篇 |
| 划分 | 8:1:1 固定（SEED=42 置换）：train 3115 / val 389 / **test 390（全程未被任何 agent 触碰）** |
| 预处理 | 小写 + 正则分词；词表 20000（MIN_FREQ 过滤）；截断 MAX_LEN=256；特征缓存 `data_cache.npz` |
| 指标 | val_loss（`prepare.evaluate` 统一口径，固定 batch 512） |

### 任务二 · 字符级语言建模（lm / lm300）

| 项 | 值 |
|---|---|
| 数据集 | tinyshakespeare（karpathy/char-rnn 的 input.txt 原始文件，仓库内 `tinyshakespeare.txt`） |
| 规模 | **1,115,394 字符**，词表 **65** |
| md5 | `6fb458f1232090904fb40fe944165e91` |
| 划分 | 位置划分 90/5/5（train ~1.00M / val ~55.8k / test ~55.4k 字符），固定不重叠 |
| 评估 | 固定 128 个不重叠块（BLOCK=256，等距取样，确定性）；指标 val_loss（CE）与 bpb 双报 |

## 5. 协议常量（agent 禁改，写死在 prepare.py）

| 项 | 60s 系列 | 300s 系列 |
|---|---|---|
| TIME_BUDGET_SECONDS | 60.0 | 300.0 |
| SEED（划分/采样） | 42 | 42 |
| 实验上限 | ≤8 次/臂 | ≤8 次/臂 |
| 任务书总时限 | 25 分钟 | 60 分钟 |
| 保留门槛 | 分类 0.002 / LM 由 agent 依 program 自定 | 同左 |

## 6. 三臂定义

| 臂 | .claude/skills 内容 | 技能来源 |
|---|---|---|
| A | tuning-playbook + fast-dl-training + review-experiment（全部三个） | tuning-playbook 为本仓库蒸馏；另两个拷自 `scc-SKILLS/automl/` |
| B | 空目录（无技能） | — |
| C | 仅 fast-dl-training | 同上 |

任务书（program.md）：60s 系列分类臂 = `replicate/A/program.md`（裸任务书，三臂逐字一致）；
LM 臂 = `lm/A/program.md`（同构裸任务书）。300s 系列分别在其基础上仅改预算数字
（"60 秒"→"300 秒（5 分钟）"、"约 60s"→"约 300s"、"25 分钟"→"60 分钟"），
三臂仍逐字一致（diff 校验）。

## 7. 统一 test 复测口径

`eval_te.py`（人类基建）：以 `__main__` 方式 exec 臂的最终 train.py，包裹
`prepare.evaluate` 截获每次评估的模型引用；训练结束后用**最后一次评估的模型**
（即该臂自报口径的终版权重）在 val / test 双评估，各 5 次完整重训。
TEJSON 行含 val_loss / test_loss（LM 另含 bpb，分类另含 acc）。

## 8. 运行时间线（300s 系列，本地时间 2026-12-06/07）

| 阶段 | 起止 |
|---|---|
| lm300 基线 sanity | 19:28–19:33（val 1.9561，34.5k 步） |
| lm300 臂 A | 19:32–20:39 |
| lm300 臂 B | 20:39–21:31 |
| lm300 臂 C | 21:31–22:23 |
| lm300 test 复测 ×15 | 22:23–23:39 |
| cls300 臂 A | 23:39–00:20 |
| cls300 臂 B | 00:20–01:03 |
| cls300 臂 C | 01:03–01:55 |
| cls300 test 复测 ×15 | 01:55–03:09 |

## 9. 版本锚点

| 项 | 值 |
|---|---|
| 仓库 commit（lm300 发射时） | `5704467`（main） |
| 协议规则版本 | tuning-protocol.yaml：31 条（27 蒸馏 + 4 反哺），meta.version 1.0 |
| 60s 系列运行时同本表第 1–4 节（同一机器/环境/数据缓存） | — |
