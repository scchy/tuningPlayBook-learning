#!/usr/bin/env bash
# watch_v2.3_repilot.sh — v2.2 pilot（B 臂运行中）结束后自动切换 v2.3 并重跑 pilot。
# 背景：v2.2 pilot 的 A 臂已证实「盘点后仍不采纳」（0 次 Skill/0 读协议/0 规则 ID），
# 用户选方案 2：program.md 物料条款升格为指令性。模板已改好；本脚本负责等当前
# 实例退出后再动脚本文件（运行中的 bash 实例不重读模板，但会继续读脚本字节，
# 故版本号替换必须等它退出）。
set -euo pipefail
B=/home/scc/sccWork/exp300v2-harness
cd "$B"

while ! grep -qE "PILOT_DONE|PILOT_WITH_FAILURES" pilot.log; do
  sleep 60
done
if grep -q "PILOT_WITH_FAILURES" pilot.log; then
  echo "$(date '+%F %T') v2.2 pilot 存在失败臂，不自动重跑，交人工处理" >&2
  exit 1
fi

# 版本升 v2.3（此刻运行实例已退出，改脚本安全）
sed -i 's/^PROTOCOL_VERSION=v2.2$/PROTOCOL_VERSION=v2.3/' run_exp300v2.sh
grep -q '^PROTOCOL_VERSION=v2.3$' run_exp300v2.sh || { echo "版本替换失败" >&2; exit 1; }

# 归档 v2.2 pilot（A=不采纳证据，B=中性条款对照，均留档）
mkdir -p runs/_v2.2_pilot
mv runs/cls_A_run1 runs/cls_B_run1 runs/_v2.2_pilot/
cp pilot.log runs/_v2.2_pilot/pilot.log
cp logs/test_results.jsonl runs/_v2.2_pilot/test_results.jsonl

echo "$(date '+%F %T') v2.3 pilot 重发（A 先行；B 随后重跑以保同文协议）"
setsid bash "$B/run_exp300v2.sh" pilot > "$B/pilot.log" 2>&1 < /dev/null &
echo "$(date '+%F %T') watcher 完成"
