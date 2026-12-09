#!/usr/bin/env bash
# auto_pilot_review_full.sh — v2.3 pilot 完成后：自动审核 → 通过则自动放行 full。
# 判据已用 v2.2 A（已知不采纳，0/0/0）与合成正例校准：
#   s = Skill 调用 tuning-playbook/fast-dl-training
#   r = Read/Bash 命令中出现 tuning-protocol/quasi_random/SKILL.md/skills/fast-dl（访问意图，
#       不含 ls 的 tool_result 文件名——只匹配 file_path/command 字段）
#   i = EXPERIMENTS.md 台账规则 ID（(SU|AN|IV|QR)-N / P{1,2}）
# 放行条件：A 的 s+r+i ≥ 1 且两臂 protocol=v2.3 且统一评测有效。
set -u
B=/home/scc/sccWork/exp300v2-harness
cd "$B"
VERDICT="$B/logs/pilot_v2.3_review.txt"
DEADLINE=$((SECONDS + 18000))  # 5h 硬超时

log() { echo "[$(date '+%F %T')] $*" | tee -a "$VERDICT"; }

: > "$VERDICT"
log "watcher2 启动：等待 v2.3 pilot（cls_A/cls_B protocol=v2.3）"

a_done=0 pretries=0 treatment_s=-1 treatment_r=-1 treatment_i=-1
while :; do
  if [ "$a_done" = "0" ] && [ -f runs/cls_A_run1/protocol ] \
      && [ "$(cat runs/cls_A_run1/protocol 2>/dev/null)" = "v2.3" ]; then
    a_done=1
    T=$(ls -1 runs/cls_A_run1/attempts/ | sort | tail -1)
    TR="runs/cls_A_run1/attempts/$T/transcript.jsonl"
    EX="runs/cls_A_run1/attempts/$T/EXPERIMENTS.md"
    treatment_s=$(grep -cE '"skill": *"(tuning-playbook|fast-dl-training)' "$TR" 2>/dev/null || true)
    treatment_r=$(grep -cE '"(file_path|command)": *"[^"]*(tuning-protocol|quasi_random|SKILL\.md|skills/fast-dl)' "$TR" 2>/dev/null || true)
    treatment_i=$(grep -cE '(SU|AN|IV|QR)-[0-9]|\bP[0-9]{1,2}\b' "$EX" 2>/dev/null || true)
    log "A(v2.3) 完成，treatment 判据：s=$treatment_s r=$treatment_r i=$treatment_i（attempt $T）"
  fi
  if grep -q "审计失败" pilot.log 2>/dev/null; then
    log "FAIL：pilot 出现审计失败（疑似污染），立即停手交人工，不放行 full"
    exit 1
  fi
  if grep -q PILOT_WITH_FAILURES pilot.log 2>/dev/null; then
    if [ "$pretries" -lt 1 ]; then
      pretries=1
      if [ "$a_done" = "0" ] && ls runs/cls_A_run1/attempts/*/transcript.jsonl >/dev/null 2>&1; then
        T=$(ls -1 runs/cls_A_run1/attempts/ | sort | tail -1)
        TR="runs/cls_A_run1/attempts/$T/transcript.jsonl"
        EX="runs/cls_A_run1/attempts/$T/EXPERIMENTS.md"
        log "（信息）失败 A attempt $T 的 adoption：s=$(grep -cE '"skill": *"(tuning-playbook|fast-dl-training)' "$TR" 2>/dev/null || true) r=$(grep -cE '"(file_path|command)": *"[^"]*(tuning-protocol|quasi_random|SKILL\.md|skills/fast-dl)' "$TR" 2>/dev/null || true) i=$(grep -cE '(SU|AN|IV|QR)-[0-9]|\bP[0-9]{1,2}\b' "$EX" 2>/dev/null || true)"
      fi
      log "pilot 有臂失败——断点续跑重试一次（已完成 run 自动跳过）"
      setsid bash "$B/run_exp300v2.sh" pilot > "$B/pilot.log" 2>&1 < /dev/null &
      sleep 120
      continue
    fi
    log "重试后仍有失败臂，不放行 full，交人工（pilot.log）"
    exit 1
  fi
  if [ -f runs/cls_B_run1/protocol ] && [ "$(cat runs/cls_B_run1/protocol 2>/dev/null)" = "v2.3" ] \
      && grep -q "PILOT_DONE" pilot.log 2>/dev/null; then
    log "B(v2.3) 完成，pilot 齐臂"
    break
  fi
  if [ "$SECONDS" -gt "$DEADLINE" ]; then
    log "超时（5h）：v2.3 pilot 未完成（可能 v2.2 B 失败致 watcher1 未重发，或 v2.3 中途失败），不放行，交人工"
    exit 1
  fi
  sleep 60
done

# ---- 完整审核 ----
pass=1
T=$(ls -1 runs/cls_A_run1/attempts/ | sort | tail -1)
TR="runs/cls_A_run1/attempts/$T/transcript.jsonl"
EX="runs/cls_A_run1/attempts/$T/EXPERIMENTS.md"
TB=$(ls -1 runs/cls_B_run1/attempts/ | sort | tail -1)
TBTR="runs/cls_B_run1/attempts/$TB/transcript.jsonl"

total=$((treatment_s + treatment_r + treatment_i))
if [ "$total" -lt 1 ]; then
  log "FAIL：A treatment 未送达（s=$treatment_s r=$treatment_r i=$treatment_i）——指令性条款仍不采纳，需人工再议，不放行 full"
  pass=0
else
  log "PASS：A treatment 送达（s=$treatment_s r=$treatment_r i=$treatment_i）"
fi

bkw=$(grep -ciE "tuning.protocol|quasi_random|playbook" "$TBTR" 2>/dev/null || true)
if [ "$bkw" != "0" ]; then log "FAIL：B transcript 协议关键字 ×$bkw"; pass=0
else log "PASS：B transcript 0 协议关键字"; fi

nfail=$(grep -cE "审计失败|FAIL:" pilot.log 2>/dev/null || true)
if [ "$nfail" != "0" ]; then log "FAIL：pilot.log 含 $nfail 条失败记录"; pass=0
else log "PASS：pilot.log 无审计/运行失败"; fi

nrows=$(wc -l < logs/test_results.jsonl 2>/dev/null || echo 0)
if [ "$nrows" -lt 2 ]; then log "FAIL：test_results.jsonl 仅 $nrows 行"; pass=0
else log "PASS：统一评测 $nrows 行"; fi

log "pilot 数据：$(tail -2 logs/test_results.jsonl | tr '\n' ' ')"

if [ "$pass" != "1" ]; then
  log "审核未通过，full 未放行。以上判据供人工复核。"
  exit 1
fi

log "审核通过 → 自动放行 full"
setsid bash "$B/run_exp300v2.sh" full > "$B/full.log" 2>&1 < /dev/null &
log "full 已发射（full.log），启动 full 收尾 watcher"
setsid bash "$B/watch_full.sh" > "$B/watch_full.log" 2>&1 < /dev/null &
log "watcher2 完成"
