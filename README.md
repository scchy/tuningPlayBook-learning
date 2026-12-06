<div align="center">

# Tuning Playbook 学习笔记

**《Deep Learning Tuning Playbook》中文学习笔记 —— 把 Google 官方调参手册真正读懂、用起来**

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-GitHub%20Pages-42b983?style=flat-square&logo=github)](https://scchy.github.io/tuningPlayBook-learning/)
[![License](https://img.shields.io/badge/License-CC%20BY%204.0-blue?style=flat-square)](./LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen?style=flat-square)](./CONTRIBUTING.md)
[![原版](https://img.shields.io/github/stars/google-research/tuning_playbook?label=%E5%8E%9F%E7%89%88&style=flat-square)](https://github.com/google-research/tuning_playbook)

📈 深度学习调参 · 🔬 科学的实验方法 · 🤖 个人实践批注

</div>

---

## 🇨🇳 这是什么

[Google Research & DeepMind《Deep Learning Tuning Playbook》](https://github.com/google-research/tuning_playbook) 是一份面向从业者的深度学习调参方法论手册，覆盖了「如何开始一个新项目 → 如何科学地设计实验 → 如何决定训练时长 → 常见工程坑」的完整流程。

本仓库是它的**中文学习笔记**：

- **不是逐句翻译**——用自己的话梳理方法论，按上手顺序重组内容
- **🤖 个人批注**——标 🤖 的段落是笔者的实践经验补充，非原文内容
- **📖 术语对照**——全文统一译法（如 *nuisance hyperparameter* → 干扰超参数），配 [中英对照表](https://scchy.github.io/tuningPlayBook-learning/#/zh-cn/0.术语对照表)
- **📊 原版插图**——收录超参数轴图、隔离图、训练不稳定示例等关键图示
- **🌙 阅读体验**——支持全文搜索、明暗主题切换、代码一键复制、公式渲染
- **🤖 Agent 友好**——方法论蒸馏为机器可读协议 + 零依赖准随机搜索工具，可直接嵌入 autoresearch 循环（见下节）

## 📚 目录

| 章节 | 一句话简介 |
| --- | --- |
| [0. 术语中英对照表](https://scchy.github.io/tuningPlayBook-learning/#/zh-cn/0.术语对照表) | 读前速览，统一全文译法 |
| [1. 如何开始新项目](https://scchy.github.io/tuningPlayBook-learning/#/zh-cn/1.如何开始新项目) | 模型结构、优化器、batch size 与初始配置 |
| [2. 科学的调参方法](https://scchy.github.io/tuningPlayBook-learning/#/zh-cn/2.科学的调参方法) | ⭐ 核心：增量调整策略、科学/干扰/固定超参数、实验设计 |
| [3. 如何决定训练运行次数](https://scchy.github.io/tuningPlayBook-learning/#/zh-cn/3.如何决定每次训练运行数) | 计算受限与否、多轮调参（Round 1 → Round 2） |
| [4. 训练过程中的其他经验](https://scchy.github.io/tuningPlayBook-learning/#/zh-cn/4.训练过程中的其他经验) | 输入管道、定期评估、检查点、BN 细节、多主机 |
| [5. 常见问题 FAQ](https://scchy.github.io/tuningPlayBook-learning/#/zh-cn/5.常见问题FAQ) | 学习率计划、Adam 调参预算、准随机搜索、调试优化失败 |

## 🚀 如何使用

**在线阅读（推荐）**：<https://scchy.github.io/tuningPlayBook-learning/>

**本地阅读**：

```bash
# 任选其一
npx docsify-cli serve ./docs
python3 -m http.server -d ./docs 8080
```

然后浏览器打开 `http://localhost:8080`。

## 🤖 Agent / autoresearch 用法

文档是给人读的；这个仓库同时把方法论**蒸馏成 agent 能直接执行的三件套**：

| 路径 | 是什么 |
| --- | --- |
| [`agents/tuning-protocol.yaml`](./agents/tuning-protocol.yaml) | 知识本体：31 条带 ID 的规则（27 条 Playbook 蒸馏 + 4 条消融实验反哺）、4 道阶段闸门（setup → design → analysis → adoption）、优化不稳定修复阶梯、Adam 调参预算表 |
| [`tools/quasi_random_search.py`](./tools/quasi_random_search.py) | 零依赖准随机搜索采样器（shifted Halton 序列）：JSON 定义搜索空间，输出 JSONL 试验配置，支持条件超参数 |
| [`.claude/skills/tuning-playbook/SKILL.md`](./.claude/skills/tuning-playbook/SKILL.md) | Claude Code 技能入口：被调参/实验设计/训练诊断类请求触发，按协议四阶段执行 |

**实战记录**：[`examples/autoresearch-demo/`](./examples/autoresearch-demo/) —— karpathy autoresearch 式实验室（prepare.py 禁改 / train.py 归 agent / 固定墙钟预算），**两个任务 × 三臂技能消融**，60s 与 300s 两代预算系列共 19 次完整 agent 运行：统一 test 口径抓出最高 +319% 的验证集选择偏差、300s 分类域 val/test 排名完全倒置（技能臂 17σ 夺冠）与 LM 域无技能臂 22σ 反超，5 条发现反哺成协议规则。复现元数据（数据 md5 / agent 模型端点 / 时间线）见 [`ENVIRONMENT.md`](./examples/autoresearch-demo/ENVIRONMENT.md)，可视化 [`run-viz.html`](./examples/autoresearch-demo/run-viz.html)、交互流程图 [`diagrams/`](./examples/autoresearch-demo/diagrams/)，全过程见 [REPORT.md](./examples/autoresearch-demo/REPORT.md)。

**在本仓库内**用 Claude Code：技能已内置，直接提"帮我设计调参实验"即可触发。

**嵌入你自己的研究项目**（保持相对布局拷贝三处即可，无任何依赖）：

```bash
cp -r tuningPlayBook-learning/agents                          your-project/agents
cp    tuningPlayBook-learning/tools/quasi_random_search.py    your-project/tools/
cp -r tuningPlayBook-learning/.claude/skills/tuning-playbook  your-project/.claude/skills/
```

工具单用示例：

```bash
# 内置自检
python3 tools/quasi_random_search.py --selftest
# 从搜索空间生成 16 组试验（seed 固定可复现）
python3 tools/quasi_random_search.py --space space.json --n 16 --seed 42 --out trials.jsonl
```

agent 使用协议的约定与验证命令见 [`AGENTS.md`](./AGENTS.md)。

## 🤔 适合谁读

- 想从「碰运气调参」进阶到「系统化调参」的深度学习工程师
- 准备打比赛 / 做实验、希望把有限算力花在刀刃上的研究者
- 需要快速查阅调参 checklist 与术语的团队

## 🤝 贡献

发现错译、排版问题或有好的实践经验想补充？欢迎提 [Issue](https://github.com/scchy/tuningPlayBook-learning/issues) / [PR](https://github.com/scchy/tuningPlayBook-learning/pulls)，参与方式见 [CONTRIBUTING.md](./CONTRIBUTING.md)。

## 🙏 致谢

- 原作 [google-research/tuning_playbook](https://github.com/google-research/tuning_playbook)（Apache-2.0）
- 文档站点由 [docsify](https://docsify.js.org) 驱动

## ⭐ Star History

[![Star History Chart](https://api.star-history.com/svg?repos=scchy/tuningPlayBook-learning&type=Date)](https://star-history.com/#scchy/tuningPlayBook-learning&Date)

## 📄 许可

- 本笔记内容以 [CC BY 4.0](./LICENSE) 发布，转载请注明原作与本仓库
- 引用的原 Playbook 内容版权归 Google Research & DeepMind 所有（Apache-2.0）

---

## 🇬🇧 English

Chinese study notes for the [Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook) by Google Research & DeepMind — not a literal translation, but a systematic reorganization with personal annotations (marked with 🤖), a bilingual glossary, and the original figures. Topics covered: starting a new ML project, scientific tuning strategy (scientific / nuisance / fixed hyperparameters), deciding how long to train, and practical engineering tips (profiling, periodic evaluation, checkpointing, batch norm details, multi-host pipelines), plus an FAQ on debugging optimization failures.

**Agent-native**: the methodology is also distilled into a machine-readable protocol (`agents/tuning-protocol.yaml`, 31 IDed rules — 27 distilled from the playbook + 4 backflowed from our own ablation experiments — plus phase gates), a zero-dependency shifted-Halton quasi-random search sampler (`tools/quasi_random_search.py`), and a Claude Code skill (`.claude/skills/tuning-playbook/`) — copy the three paths into any research project to drive autoresearch tuning loops. See [AGENTS.md](./AGENTS.md).

**[Read online](https://scchy.github.io/tuningPlayBook-learning/) · [Original playbook](https://github.com/google-research/tuning_playbook)**

Licensed under [CC BY 4.0](./LICENSE).

<div align="center"><sub>如果这份笔记对你有帮助，欢迎点一个 ⭐ 让更多人看到</sub></div>
