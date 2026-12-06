#!/usr/bin/env bash
# rerun.sh — 一键复现（karpathy/autoresearch 式）：
# 发射一个全新的 claude -p 无头 agent，它只凭 program.md（人类写的"研究组织代码"）
# 与 3 个技能（tuning-playbook / fast-dl-training / review-experiment），
# 自主修改 train.py、跑实验、记日志、保留或回滚。
#
# 依赖：claude CLI（已登录）；torch 解释器见 program.md（默认 LLM conda 环境）。
set -euo pipefail
cd "$(dirname "$0")/../.."   # 仓库根目录
D=examples/autoresearch-demo

# 重置 agent 产物（实验室三件套与数据缓存保留；train.py 从冻结基线重置——
# 多臂/复跑实验必须从同一冻结起点开始）
rm -rf "$D/working" "$D/snapshots" \
       "$D/AGENT_LOG.md" "$D/SUMMARY.md" "$D/transcript.jsonl" "$D/transcript.md"
mkdir -p "$D/snapshots"
cp "$D/baseline_train.py" "$D/train.py"

# 发射无头 agent，stream-json 全程录制
claude -p "阅读 examples/autoresearch-demo/program.md，严格按其规定执行完整的自主研究循环（步骤 0-3，含 EDA、基线、实验循环与收尾）。" \
  --allowedTools "Skill" "Read" "Write" "Edit" "Glob" "Grep" "Bash" "TodoWrite" \
  --output-format stream-json --verbose > "$D/transcript.jsonl"

# 渲染可读飞行记录
python3 examples/autoresearch-demo/render_transcript.py \
  "$D/transcript.jsonl" > "$D/transcript.md"

echo "完成：$D/{AGENT_LOG.md, SUMMARY.md, transcript.md, snapshots/, working/}"
