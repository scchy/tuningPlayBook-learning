# 《Deep Learning Tuning Playbook》学习笔记

本仓库是 [Google Research & DeepMind《Deep Learning Tuning Playbook》](https://github.com/google-research/tuning_playbook) 的中文学习笔记：**不是逐句翻译**，而是用自己的话系统梳理调参方法论，并附上 🤖 个人实践经验批注。

> 💡 右上角可切换明暗主题，左下角/导航栏支持全文搜索。

## ✨ 笔记特点

- **方法论优先**：按「开始项目 → 设计实验 → 决定训练时长 → 工程经验 → FAQ」重组内容，比原文更贴合上手顺序
- **🤖 个人批注**：标 🤖 的段落是笔记作者（我）的个人补充与实践心得，非原文内容
- **📖 术语对照表**：全文统一术语译法（如 *nuisance hyperparameter* → 干扰超参数），配合[中英对照表](zh-cn/0.术语对照表.md)阅读
- **📊 原版插图**：收录原 Playbook 的关键图示（超参数轴图、隔离图、训练不稳定示例等）

## 📚 目录

| 章节 | 内容一句话 |
| --- | --- |
| [0. 术语中英对照表](zh-cn/0.术语对照表.md) | 读前速览，统一全文译法 |
| [1. 如何开始新项目](zh-cn/1.如何开始新项目.md) | 模型结构、优化器、batch size 与初始配置的选择 |
| [2. 科学的调参方法](zh-cn/2.科学的调参方法.md) | 核心：增量调整策略、科学/干扰/固定超参数、设计实验与解读结果 |
| [3. 如何决定训练运行次数](zh-cn/3.如何决定每次训练运行数.md) | 计算受限与否的两种情形、多轮调参（Round 1 → Round 2） |
| [4. 训练过程中的其他经验](zh-cn/4.训练过程中的其他经验.md) | 输入管道、定期评估、检查点、BN 细节与多主机注意事项 |
| [5. 常见问题 FAQ](zh-cn/5.常见问题FAQ.md) | 学习率计划、Adam 调参预算、准随机搜索、优化失败的调试 |

## 🤔 适合谁读

- 有一定深度学习实践基础、想从「碰运气调参」进阶到「系统化调参」的工程师
- 准备打比赛 / 做实验、希望把有限算力花在刀刃上的研究者
- 想快速查阅调参 checklisk 与术语的团队

## 🔖 标记约定

| 标记 | 含义 |
| --- | --- |
| 🤖 | 笔记作者的个人批注，非原文内容 |
| <font color=darkred>红色文字</font> | 原文强调的重点结论 |
| Figure N | 与[原版 Playbook](https://github.com/google-research/tuning_playbook) 编号一致的插图 |

## 🙏 致谢

- 原作：[google-research/tuning_playbook](https://github.com/google-research/tuning_playbook)（Apache-2.0）
- 本笔记的整理与发布遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，转载请注明原作与本仓库
