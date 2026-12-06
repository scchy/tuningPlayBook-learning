# 我把 Google 调参手册做成了 agent 协议，然后被它拦下了四次

> [!WARNING] 已过时（phase 1 归档）
> 本稿写于旧版 numpy-MLP demo 时期，其引用的 `examples/autoresearch-demo/plots/` 产物已随
> karpathy 式实验室重构删除。现行文章为 `writing/drafts/mother-draft.md`（两任务 × 三臂消融）。
> 保留仅供选题参考，数字与产物路径不再核对。

> 适合发 CSDN / 知乎 / 掘金。发布前把链接换成自己的、图用 examples/autoresearch-demo/plots/ 里的。
> 标签建议：`深度学习` `调参` `AI-Agent` `autoresearch` `机器学习`

---

2022 年底，Google Research 和 DeepMind 的工程师发了一份开源手册——[《Deep Learning Tuning Playbook》](https://github.com/google-research/tuning_playbook)。它不聊 SOTA，只回答一个问题：**给定算力，如何系统地调出一个好模型**。

我把它读了两遍，整理成中文笔记（[仓库在这](https://github.com/scchy/tuningPlayBook-learning)）。但 2026 年再只发一份"翻译笔记"就没意思了——**agent 时代，知识应该长成 agent 能直接执行的东西**。所以我把整本手册蒸馏成了三件套：

1. `agents/tuning-protocol.yaml` —— 31 条带 ID 的规则（27 条 Playbook 蒸馏 + 4 条实验反哺）+ 4 道阶段闸门（机器可读）
2. `tools/quasi_random_search.py` —— 零依赖准随机搜索采样器（手册钦点的探索阶段算法）
3. `.claude/skills/tuning-playbook/` —— Claude Code 技能入口

然后我做了一件最有说服力的事：**让 agent 按这套协议真实跑完一轮调参循环，全程记录**。任务是 sklearn digits 手写数字 + 纯 numpy 手写的 MLP（无框架依赖，单次训练 0.3 秒，全流程 3 分钟可复现）。

结果比我预期的有意思——**协议在四个关键位置拦下了我（和 agent）会犯的错**。

## 拦截一：搜索空间贴边，差点得出错误结论

第一轮实验（SGD vs Adam 各 12 个准随机试验）跑完，Adam 的最佳学习率是 0.028——正好贴着搜索空间上边界 0.03。

没有协议的剧本：「最优 lr ≈ 0.03，收工。」
协议的规则 AN-1：**最佳点贴近边界 = 空间可疑，必须扩维重跑。**

扩到 0.3 之后真相出来了：最优确实在 0.029 附近，但上方是单调退化区。这次扩维没涨点，却排除了一整个未知区域——这正是手册"探索优先于开发"的含义。

## 拦截二：调参循环里撞上真实的训练发散

探测极端学习率时（momentum=0.99）：lr=3 还能训（0.58），lr=4 直接发散，梯度范数爆到 10^153。夹逼出 `unstable_base_learning_rate ∈ (3, 4]`。

然后按协议的**修复阶梯按序执行、命中即止**：

| 阶梯 | 尝试 | 结果 |
| --- | --- | --- |
| ① learning rate warmup | 50/150/400 步三档扫描 | ❌ 全部随后发散 |
| ② gradient clipping | clip=5 | ✅ 稳定收敛到 0.9778 |

warmup 失败是有原因的：momentum 0.99 的有效学习率是 lr/(1−m)=500，这种不稳定不是初始化问题，warmup 治不了本。**如果没有阶梯顺序，我大概率会在 warmup 上耗掉一晚上。** 最后本轮"发布"的不是某个超参数，而是一项管道能力：加一行 clip 代码，让 lr=5 从发散变成可训练。

## 拦截三和四：最后一步，协议拒绝发布"涨点"

两个最佳配置单次都是 0.9889，基线 0.9767——看起来调参成功了吧？协议要求发布前用 5 个种子复测（规则 AD-1）：

| 候选 | 单次 | 5 种子复测 | 判定 |
| --- | --- | --- | --- |
| SGD lr=0.018 | 0.9889 | 0.9744 ± 0.0084 | ❌ 比基线还差 0.2pp |
| Adam lr=0.029 | 0.9889 | 0.9822 ± 0.0073 | ❌ +0.56pp < 噪声 σ≈1.2pp |

单次的 0.9889 只是幸运种子。合并再训练方差约 1.2pp，0.56pp 的"提升"淹没在噪声里。**没有协议的剧本：宣布涨点、发文章、下季度复现不出来。** 手册原话：只采纳改进超过其引入复杂性的改动——而判断"是否真的改进"，先要知道你的噪声有多大。

## 这套东西怎么用

```bash
git clone https://github.com/scchy/tuningPlayBook-learning
cd tuningPlayBook-learning && claude    # 技能自动生效
# 直接说："按 tuning-playbook 协议对我的任务跑一轮调参循环"
```

或者把 `agents/`、`tools/`、`.claude/skills/tuning-playbook/` 三个目录拷进你自己的研究项目（零依赖），autoresearch 循环里的 agent 就会：每轮实验只回答一个问题、输出超参数三分类表（scientific / nuisance / fixed）、用准随机搜索出试验、事后按规则检查边界和曲线、发布前强制复测方差。

完整的飞行记录（每一轮的目标、数字、规则引用）在 [examples/autoresearch-demo/REPORT.md](https://github.com/scchy/tuningPlayBook-learning/blob/main/examples/autoresearch-demo/REPORT.md)，`bash rerun.sh` 三分钟复现全部数字。

## 五条仍然值得背下来的原则

前面是"新杯"，酒还是那杯酒——手册里这些观点值得每个调参的人记住：

1. **batch size 不是用来调性能的**——它调的是速度和资源；每个 batch size 把优化器/正则化调到位后，最终性能基本无差（Shallue et al. 2018）
2. **时间花在理解问题上，而不是刷验证集**——探索优先于开发
3. **动手前先做超参数三分类**——scientific / nuisance / fixed，想不清楚这个，实验做完也理不出结论
4. **别调 max_train_steps**——固定它，用回溯最佳检查点，看最佳步数落点
5. **探索阶段准随机搜索 > 贝叶斯优化**——非自适应、可复现、高并发下不吃亏

- 📖 中文笔记（在线版）：<https://scchy.github.io/tuningPlayBook-learning/>
- 💻 仓库（含协议/采样器/技能/实战记录）：<https://github.com/scchy/tuningPlayBook-learning>
- 📄 原版手册：<https://github.com/google-research/tuning_playbook>

如果对你有帮助，点个 ⭐ 是对整理者最大的鼓励。

---

**写文小抄（发布时删除本节）**：
- 标题备选：「我把 Google 调参手册做成了 Agent 协议，然后被它拦下四次」「Agent 时代的调参：协议拦住了我要发布的假涨点」
- 配图：`plots/instability_ladder.png`（发散vs修复，最抓眼球）、`plots/axis_adam.png` + `plots/axis_adam_ext.png`（贴边扩维前后对比）、`plots/curves_adam_ext.png`
- CSDN 需传本地图；知乎可直接贴
- 数字全部来自真实运行，rerun.sh 可复现，文中不要手改数字
