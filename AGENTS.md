# AGENTS.md — 面向 coding agent 的仓库说明

本仓库有**双重身份**，请先判断你被调用时的角色：

## 角色 A：消费方（你是调参 agent，在用户的研究项目中工作）

本仓库提供《Deep Learning Tuning Playbook》的机器可读蒸馏，供 autoresearch /
迭代调参循环直接使用：

| 路径 | 内容 |
| --- | --- |
| `agents/tuning-protocol.yaml` | 知识本体：31 条带 ID 规则（27 条 Playbook 蒸馏 + 4 条消融实验反哺）、4 道阶段闸门、不稳定修复阶梯、Adam 调参预算表 |
| `.claude/skills/tuning-playbook/SKILL.md` | Claude Code 入口：四阶段执行流程 |
| `tools/quasi_random_search.py` | 零依赖准随机搜索采样器（shifted Halton），生成 JSONL 试验配置 |
| `examples/autoresearch-demo/` | 端到端实战记录：三臂技能消融（2 任务 × 13 次 agent 运行）+ 可一键复现的 rerun.sh（先读其 REPORT.md 学习预期输出格式） |
| `.claude/skills/{fast-dl-training,review-experiment}` | 消融实验引入的另两个技能（训练性能 / 实验日志），与本协议技能组合使用 |

最小复用方式（拷入用户项目根目录，保持相对布局）：

```bash
cp -r tuningPlayBook-learning/agents                        <project>/agents
cp -r tuningPlayBook-learning/tools/quasi_random_search.py  <project>/tools/
cp -r tuningPlayBook-learning/.claude/skills/tuning-playbook <project>/.claude/skills/
```

使用协议时的输出约定：结论引用规则 ID；偏离规则要显式声明；每轮实验保持单一目标。

## 角色 B：维护方（你在本仓库内做开发）

- 内容约定见 `CONTRIBUTING.md`（术语以 `docs/zh-cn/0.术语对照表.md` 为准；
  🤖 标记个人批注；`<font color=darkred>` 标重点）。
- 修改 `agents/tuning-protocol.yaml` 后必须验证：

  ```bash
  python3 -c "import yaml; yaml.safe_load(open('agents/tuning-protocol.yaml', encoding='utf-8'))"
  python3 -I tools/quasi_random_search.py --selftest
  ```

- 站点为 docsify 纯静态（`docs/`），无需构建；本地预览
  `python3 -m http.server -d docs 8080`。内容在 GitHub Pages 从 `main` 自动发布。
- 中文文件名（`docs/zh-cn/*.md`）被 `_sidebar.md` 和交叉链接引用，改名需全仓同步。

## 引用

- 原作：https://github.com/google-research/tuning_playbook （Apache-2.0）
- 本仓库内容：CC BY 4.0
