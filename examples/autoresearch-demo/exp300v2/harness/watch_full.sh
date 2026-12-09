#!/usr/bin/env bash
# watch_full.sh — full 16 次运行的收尾 watcher：等 ALL_DONE / DONE_WITH_FAILURES；
# 失败则断点续跑重试（run_exp300v2.sh 会跳过已完成 run）。
# 12-08 教训：token plan 5h 限额窗（16:00–17:57）烧穿了单次重试预算——
# 现改为最多 12 次重试、每次间隔 30min（可覆盖 >5h 的限额窗），40h 硬超时不变。
set -u
B=/home/scc/sccWork/exp300v2-harness
cd "$B"
FINAL="$B/logs/full_final.txt"
DEADLINE=$((SECONDS + 144000))  # 40h 硬超时
RETRY_MAX=12
RETRY_GAP=1800  # 30min
retries=0

log() { echo "[$(date '+%F %T')] $*" | tee -a "$FINAL"; }

: > "$FINAL"
log "watcher3 启动：等待 full 终态（full.log，重试预算 $RETRY_MAX × ${RETRY_GAP}s）"
while :; do
  if grep -q "ALL_DONE" full.log 2>/dev/null; then
    log "ALL_DONE：18 个独立运行及统一评测全部完成"
    break
  fi
  if grep -q "DONE_WITH_FAILURES" full.log 2>/dev/null; then
    if [ "$retries" -lt "$RETRY_MAX" ]; then
      retries=$((retries + 1))
      log "DONE_WITH_FAILURES：第 $retries/$RETRY_MAX 次重试，先等 ${RETRY_GAP}s（限流窗恢复）再断点续跑"
      sleep "$RETRY_GAP"
      if grep -q "ALL_DONE" full.log 2>/dev/null; then
        log "等待期间另一实例已完成（ALL_DONE）"
        break
      fi
      mv full.log "full_retry${retries}.log"
      setsid bash "$B/run_exp300v2.sh" full > "$B/full.log" 2>&1 < /dev/null &
      sleep 120
      continue
    fi
    log "重试预算（$RETRY_MAX 次）用尽仍 DONE_WITH_FAILURES，交人工（full.log / full_retry*.log）"
    break
  fi
  if [ "$SECONDS" -gt "$DEADLINE" ]; then
    log "超时（40h）：full 未达终态，交人工"
    break
  fi
  sleep 300
done

log "—— 当前 test_results.jsonl（$(wc -l < logs/test_results.jsonl 2>/dev/null || echo 0)/18）——"
cat logs/test_results.jsonl 2>/dev/null >> "$FINAL" || true
log "watcher3 结束"
