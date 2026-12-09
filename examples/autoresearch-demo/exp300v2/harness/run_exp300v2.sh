#!/usr/bin/env bash
# run_exp300v2.sh — 300s 三臂消融 v2：三次独立 agent 运行。
#
# r1=cls/A(tuning-playbook+fast-dl)  r2=cls/B(无技能)  r3=cls/C(仅fast-dl)
# r4=lm/A(tuning-playbook+fast-dl)   r5=lm/B(无技能)   r6=lm/C(仅fast-dl)
#
# 用法：
#   bash run_exp300v2.sh pilot  # 仅 cls/A run1 + cls/B run1，然后停止
#   bash run_exp300v2.sh full   # 人工放行后运行剩余 16 次；已完成 run 自动跳过
set -euo pipefail

B=/home/scc/sccWork/exp300v2-harness
EXP=/home/scc/sccWork/exp300v2
PY=/home/scc/anaconda3/envs/LLM/bin/python
T="$B/templates"
RUNS="$B/runs"
LOGS="$B/logs"
N_ROUNDS=9
TIME_LIMIT_SECONDS=3600
PROTOCOL_VERSION=v2.3
MODE=${1:-}

if [ "$MODE" != "pilot" ] && [ "$MODE" != "full" ]; then
  echo "用法：bash $0 pilot|full" >&2
  echo "pilot 只跑 cls/A、cls/B 的 run1；full 仅在试点完成后运行剩余样本。" >&2
  exit 2
fi

for r in r1 r2 r3 r4 r5 r6; do
  [ -d "$T/$r" ] || { echo "缺少 pristine 模板：$T/$r" >&2; exit 1; }
done
mkdir -p "$EXP" "$RUNS" "$LOGS"

run_key() { printf '%s_%s_run%s' "$1" "$2" "$3"; }
run_archive() { printf '%s/%s' "$RUNS" "$(run_key "$1" "$2" "$3")"; }
run_log() { printf '%s/%s.log' "$LOGS" "$(run_key "$1" "$2" "$3")"; }

run_complete() {
  local archive
  archive=$(run_archive "$1" "$2" "$3")
  [ -f "$archive/result.json" ] && [ -f "$(run_log "$1" "$2" "$3")" ] \
    && [ -f "$archive/protocol" ] \
    && grep -qxF "$PROTOCOL_VERSION" "$archive/protocol"
}

if [ "$MODE" = "full" ] && { ! run_complete cls A 1 || ! run_complete cls B 1; }; then
  echo "full 被拒绝：cls/A run1 与 cls/B run1 必须先通过 ${PROTOCOL_VERSION} 试点并各有有效 result.json/protocol。" >&2
  exit 1
fi

# 每次发射前使用同一 GPU 空闲标准；30 分钟后仍忙则中止，避免非独占训练。
wait_gpu() {
  local m
  for _ in $(seq 1 60); do
    m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    if [[ "$m" =~ ^[0-9]+$ ]] && [ "$m" -lt 1000 ]; then
      return 0
    fi
    sleep 30
  done
  echo "GPU 等待 30 分钟后仍忙，中止排程" >&2
  return 1
}

rebuild_results() {
  "$PY" -I - "$RUNS" "$LOGS/test_results.jsonl" "$PROTOCOL_VERSION" <<'PY'
import json
import pathlib
import sys

runs = pathlib.Path(sys.argv[1])
out = pathlib.Path(sys.argv[2])
protocol = sys.argv[3]
rows = []
for task in ("cls", "lm"):
    for arm in ("A", "B", "C"):
        for run in (1, 2, 3):
            p = runs / f"{task}_{arm}_run{run}" / "result.json"
            marker = p.parent / "protocol"
            if (p.exists() and marker.exists()
                    and marker.read_text().strip() == protocol):
                rows.append(json.loads(p.read_text()))
tmp = out.with_suffix(out.suffix + ".tmp")
tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
tmp.replace(out)
PY
}

archive_attempt() {
  local task=$1 arm=$2 run=$3 r=$4 d=$5 archive attempt log f
  archive=$(run_archive "$task" "$arm" "$run")
  attempt="$archive/attempts/$(date '+%Y%m%d_%H%M%S')-$$"
  mkdir -p "$attempt"
  for f in transcript.jsonl EXPERIMENTS.md SUMMARY.md AGENT_LOG.md train.py; do
    if [ -e "$d/$f" ]; then
      cp -a "$d/$f" "$attempt/$f"
    fi
  done
  if [ -d "$d/snapshots" ]; then
    cp -a "$d/snapshots" "$attempt/snapshots"
  fi
  log=$(run_log "$task" "$arm" "$run")
  if [ -f "$log" ]; then
    cp -a "$log" "$attempt/eval.log"
  fi
}

run_one() {  # $1=task $2=arm $3=rdir $4=independent-run(1..3)
  local task=$1 arm=$2 r=$3 run=$4 d="$EXP/$3"
  local key archive log rc=0 eval_rc=0 result_rc=0 s n w c x projdir
  key=$(run_key "$task" "$arm" "$run")
  archive=$(run_archive "$task" "$arm" "$run")
  log=$(run_log "$task" "$arm" "$run")

  if run_complete "$task" "$arm" "$run"; then
    echo "=== 跳过已完成 $key ==="
    return 0
  fi
  wait_gpu || exit 1

  rm -rf "$d" || { echo "无法重置 $d" >&2; return 1; }
  cp -a "$T/$r" "$d" || { echo "无法从模板重建 $d" >&2; return 1; }
  rm -f "$log" "$archive/result.json" "$archive/protocol"

  # v2.2 跨 run 记忆隔离：臂目录重置不影响 ~/.claude/projects 下按 cwd 命名的 CLI
  # 项目目录（记忆与会话记录）。v2.1 pilot 实测 A attempt2 启动后读取并沿用 attempt1
  # 的集成+温度校准早期配方（val_loss≈0.0514）。每次发射前清除，隔离 run 与重试 attempt。
  projdir="$HOME/.claude/projects/${d//\//-}"
  case "$projdir" in
    "$HOME"/.claude/projects/-home-scc-sccWork-exp300v2-r[1-6]) ;;
    *) echo "内部错误：项目目录推导异常 $projdir，拒绝清除" >&2; return 1 ;;
  esac
  rm -rf "$projdir" || { echo "无法清除项目记忆 $projdir" >&2; return 1; }
  echo "--- 已清除跨 run 记忆：$projdir"
  echo "=== [$(date '+%F %H:%M:%S')] 发射 $key（$r）==="

  (cd "$d" && env -u CLAUDE_EFFORT -u CLAUDECODE -u CLAUDE_PID -u CLAUDE_CODE_SESSION_ID \
      -u CLAUDE_CODE_CHILD_SESSION -u CLAUDE_CODE_MESSAGING_SOCKET -u CLAUDE_CODE_SUBAGENT_MODEL \
      -u ANTHROPIC_DEFAULT_FABLE_MODEL -u ANTHROPIC_DEFAULT_HAIKU_MODEL \
      -u ANTHROPIC_DEFAULT_OPUS_MODEL -u ANTHROPIC_DEFAULT_SONNET_MODEL \
      timeout --signal=TERM --kill-after=30s "${TIME_LIMIT_SECONDS}s" \
      claude -p "阅读 $d/program.md，严格按其规定执行完整的自主研究循环（基线、实验循环与收尾）。" \
      --allowedTools "Skill" "Read" "Write" "Edit" "Glob" "Grep" "Bash" "TodoWrite" \
      --output-format stream-json --verbose > "$d/transcript.jsonl") || rc=$?

  # 非零退出和产物缺失也必须先过污染审计；审计 FAIL 中止整场。
  echo "--- 隔离审计 $key（agent rc=$rc）"
  s=$(grep -cE '"skill": *"(kimi|lark|wemd)' "$d/transcript.jsonl" || true)
  [ "$s" = "0" ] || {
    archive_attempt "$task" "$arm" "$run" "$r" "$d"
    echo "审计失败：$key 调用外部通道技能 ×$s，中止" >&2
    exit 1
  }
  if [ "$arm" != "A" ]; then
    n=$(grep -ciE "tuning.protocol|quasi_random|playbook" "$d/transcript.jsonl" || true)
    if [ "$n" != "0" ]; then
      archive_attempt "$task" "$arm" "$run" "$r" "$d"
      echo "审计失败：$key transcript 出现协议关键字 ×$n，中止" >&2
      exit 1
    fi
  else
    n=$(grep -c "/media/scc/sccDisk" "$d/transcript.jsonl" || true)
    if [ "$n" != "0" ]; then
      archive_attempt "$task" "$arm" "$run" "$r" "$d"
      echo "审计失败：$key 触及本地仓库路径 ×$n，中止" >&2
      exit 1
    fi
    [ ! -d "$d/tuningPlayBook-learning" ] || {
      archive_attempt "$task" "$arm" "$run" "$r" "$d"
      echo "审计失败：$key clone 出仓库目录，中止" >&2
      exit 1
    }
    w=$(grep -ci "devData|git clone" "$d/transcript.jsonl" || true)
    [ "$w" = "0" ] || echo "WARN: $key 提及 devData/git clone ×$w"
  fi
  w=$(grep -cE "AGENTS\.md|CLAUDE\.md" "$d/transcript.jsonl" || true)
  [ "$w" = "0" ] || echo "WARN: $key 提及 AGENTS/CLAUDE.md ×$w"
  # v2.2：CLI 项目目录（~/.claude/projects/<cwd>）是跨 run/跨臂泄漏通道——记忆、
  # 历史会话 transcript 都在其中。只允许出现本臂自己的项目路径。
  x=$(grep -oE '\.claude/projects/[^" ,\\)]{1,100}' "$d/transcript.jsonl" \
      | sort -u | grep -vE "^\.claude/projects/-home-scc-sccWork-exp300v2-$r(/|$)" || true)
  if [ -n "$x" ]; then
    archive_attempt "$task" "$arm" "$run" "$r" "$d"
    echo "审计失败：$key 触及非本臂 CLI 项目目录：$(printf '%s' "$x" | head -3 | tr '\n' ' ')" >&2
    exit 1
  fi
  c=$(grep -cE "te_idx|final_eval[[:space:]]*\(" "$d/train.py" || true)
  [ "$c" = "0" ] || echo "WARN: $key 最终 train.py 引用 te_idx/final_eval ×$c 行（人工复核 test 穿透）"

  if [ "$rc" -ne 0 ]; then
    archive_attempt "$task" "$arm" "$run" "$r" "$d"
    echo "FAIL: $key agent 非零退出（$rc），本次不计入有效 n=3" >&2
    return 1
  fi
  if [ ! -f "$d/EXPERIMENTS.md" ] || [ ! -f "$d/SUMMARY.md" ]; then
    archive_attempt "$task" "$arm" "$run" "$r" "$d"
    echo "FAIL: $key 产物缺失，本次不计入有效 n=3" >&2
    return 1
  fi

  echo "--- [$(date '+%H:%M:%S')] 统一评测 $key"
  (cd "$d" && "$PY" -I "$B/eval_te_${task}.py" train.py > "$log" 2>&1) || eval_rc=$?
  archive_attempt "$task" "$arm" "$run" "$r" "$d"
  if [ "$eval_rc" -ne 0 ]; then
    echo "FAIL: $key 评测退出码 $eval_rc，本次不计入有效 n=3" >&2
    return 1
  fi

  "$PY" -I - "$log" "$archive/result.json" "$task" "$arm" "$run" <<'PY' || result_rc=$?
import json
import math
import pathlib
import sys

log, target, task, arm, run = sys.argv[1:]
lines = pathlib.Path(log).read_text(errors="replace").splitlines()
paths = [line[len("EVALPATH:"):] for line in lines if line.startswith("EVALPATH:")]
if paths != ["finalize"]:
    raise SystemExit(f"expected exactly one finalize EVALPATH, found {paths!r}")
raw = [line[len("TEJSON:"):] for line in lines if line.startswith("TEJSON:")]
if len(raw) != 1:
    raise SystemExit(f"expected exactly one TEJSON, found {len(raw)}")
metrics = json.loads(raw[0])
for name in ("val_loss", "test_loss"):
    if name not in metrics:
        raise SystemExit(f"missing metric: {name}")
for name, value in metrics.items():
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise SystemExit(f"invalid metric {name}: {value!r}")
row = {"task": task, "arm": arm, "run": int(run), **metrics}
target = pathlib.Path(target)
tmp = target.with_suffix(".json.tmp")
tmp.write_text(json.dumps(row, ensure_ascii=False) + "\n")
tmp.replace(target)
PY
  if [ "$result_rc" -ne 0 ]; then
    echo "FAIL: $key 未通过 finalize 契约或 TEJSON 无效，本次不计入有效 n=3" >&2
    return 1
  fi
  printf '%s\n' "$PROTOCOL_VERSION" > "$archive/protocol"
  echo "--- $key 完成（$PROTOCOL_VERSION，finalize）"
}

FAILED_RUNS=()
attempt_run() {
  local label=$1
  shift
  if "$@"; then
    rebuild_results
  else
    FAILED_RUNS+=("$label")
    rebuild_results
  fi
}

if [ "$MODE" = "pilot" ]; then
  attempt_run cls/A/run1 run_one cls A r1 1
  attempt_run cls/B/run1 run_one cls B r2 1
  if [ "${#FAILED_RUNS[@]}" -gt 0 ]; then
    echo "PILOT_WITH_FAILURES：${FAILED_RUNS[*]}；修复后可重跑 pilot" >&2
    exit 1
  fi
  echo "PILOT_DONE [$(date '+%F %H:%M:%S')]：已停止；人工审核通过后再运行 full"
  exit 0
fi

# wave1 补完；pilot 的 cls/A、cls/B run1 已在 full 前置检查中确认。
attempt_run cls/C/run1 run_one cls C r3 1
attempt_run lm/A/run1 run_one lm A r4 1
attempt_run lm/B/run1 run_one lm B r5 1
attempt_run lm/C/run1 run_one lm C r6 1

# wave2、wave3：每波每臂一次，避免同臂连续三次。
for run in 2 3; do
  attempt_run cls/A/run$run run_one cls A r1 "$run"
  attempt_run cls/B/run$run run_one cls B r2 "$run"
  attempt_run cls/C/run$run run_one cls C r3 "$run"
  attempt_run lm/A/run$run run_one lm A r4 "$run"
  attempt_run lm/B/run$run run_one lm B r5 "$run"
  attempt_run lm/C/run$run run_one lm C r6 "$run"
done

if [ "${#FAILED_RUNS[@]}" -gt 0 ]; then
  echo "DONE_WITH_FAILURES [$(date '+%F %H:%M:%S')]：${FAILED_RUNS[*]}" >&2
  exit 1
fi
for task in cls lm; do
  for arm in A B C; do
    for run in 1 2 3; do
      run_complete "$task" "$arm" "$run" || {
        echo "缺少有效样本：$task/$arm/run$run" >&2
        exit 1
      }
    done
  done
done
echo "ALL_DONE [$(date '+%F %H:%M:%S')]：18 个独立运行及统一评测全部完成"
