#!/usr/bin/env bash
# run_lm300.sh — LM 300 秒时间墙三臂消融编排（A→B→C 顺序执行保证 GPU 独占，
# 墙钟预算可比性成立；每臂完成后统一 test 复测 ×5）。
set -euo pipefail
ROOT=/media/scc/sccDisk/tuningPlayBook-learning/examples/autoresearch-demo/lm300
PY=/home/scc/anaconda3/envs/LLM/bin/python
cd "$ROOT"
mkdir -p logs

for arm in A B C; do
  d="$ROOT/$arm"
  # 从冻结基线重置（多臂必须同一冻结起点）
  rm -rf "$d/snapshots" "$d/EXPERIMENTS.md" "$d/SUMMARY.md" \
         "$d/transcript.jsonl" "$d/AGENT_LOG.md"
  mkdir -p "$d/snapshots"
  cp "$d/baseline_train.py" "$d/train.py"

  echo "=== [$(date +%H:%M:%S)] 发射臂 $arm（技能：$(ls $d/.claude/skills 2>/dev/null | tr '\n' ' ' || echo 无)）==="
  (cd "$d" && claude -p "阅读 $d/program.md，严格按其规定执行完整的自主研究循环（基线、实验循环与收尾）。" \
      --allowedTools "Skill" "Read" "Write" "Edit" "Glob" "Grep" "Bash" "TodoWrite" \
      --output-format stream-json --verbose > "$d/transcript.jsonl")
  ls "$d/EXPERIMENTS.md" "$d/SUMMARY.md" >/dev/null || { echo "臂 $arm 产物缺失，中止"; exit 1; }
  echo "=== [$(date +%H:%M:%S)] 臂 $arm 完成，自报终值：$(grep -o 'val_loss[^,}]*' "$d/EXPERIMENTS.md" | tail -1) ==="
done

echo "=== [$(date +%H:%M:%S)] 三臂完成，开始统一 test 复测（各 5 次，每次完整重训 300s）==="
: > logs/test_results.jsonl
for arm in A B C; do
  d="$ROOT/$arm"
  for i in 1 2 3 4 5; do
    (cd "$d" && $PY -I "$ROOT/eval_te.py" train.py > "$ROOT/logs/test_${arm}_run${i}.log" 2>&1)
    grep "TEJSON:" "$ROOT/logs/test_${arm}_run${i}.log" | sed "s/^/{$(printf '%s' "{\"arm\":\"$arm\",\"run\":$i," | cut -c2-)}" \
      | sed 's/TEJSON://' >> logs/test_results.jsonl || echo "{$arm run$i 无 TEJSON，见日志}"
    echo "--- test $arm #$i done [$(date +%H:%M:%S)]"
  done
done
echo "ALL_DONE [$(date +%H:%M:%S)]"
