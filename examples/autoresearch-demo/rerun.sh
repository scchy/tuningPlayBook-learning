#!/usr/bin/env bash
# rerun.sh — 一键复现 autoresearch 示例全过程（约 2~3 分钟，纯 CPU）。
# 依赖：numpy / scikit-learn / matplotlib（无 GPU、无深度学习框架）。
set -euo pipefail
cd "$(dirname "$0")/../.."   # 仓库根目录
PY="python3 -I"
D=examples/autoresearch-demo

echo "===== Round 0 | setup：基线 + trial variance（AD-1 前提）====="
$PY "$D/run_study.py" repeat --config "$D/spaces/baseline.json" --seeds 5 --prefix r0_baseline

echo "===== Round 1 | experiment_design：SGD vs Adam 两个独立 study（ED-4/ED-6）====="
$PY tools/quasi_random_search.py --space "$D/spaces/study_sgd.json"  --n 12 --seed 2026 --out "$D/trials/sgd.jsonl"
$PY tools/quasi_random_search.py --space "$D/spaces/study_adam.json" --n 12 --seed 2027 --out "$D/trials/adam.jsonl"
$PY "$D/run_study.py" study --trials "$D/trials/sgd.jsonl"  --prefix sgd
$PY "$D/run_study.py" study --trials "$D/trials/adam.jsonl" --prefix adam

echo "===== Round 2 | analysis：AN-1 最佳点贴边 -> 扩维重跑 ====="
$PY tools/quasi_random_search.py --space "$D/spaces/study_adam_ext.json" --n 8 --seed 2028 --out "$D/trials/adam_ext.jsonl"
$PY "$D/run_study.py" study --trials "$D/trials/adam_ext.jsonl" --prefix adam_ext

echo "===== Round 3 | instability：探测边界 + 修复阶梯 ====="
for lr in 2.0 3.0 4.0 5.0; do
  echo "{\"optimizer\":\"sgd\",\"lr\":$lr,\"momentum\":0.99,\"epochs\":30}" > /tmp/probe.json
  $PY "$D/train.py" --config /tmp/probe.json --name "probe_sgd_$lr" --outdir "$D/results" >/dev/null
done
# step1: warmup 扫描（本例全部失败）
for w in 50 150 400; do
  echo "{\"optimizer\":\"sgd\",\"lr\":5.0,\"momentum\":0.99,\"epochs\":30,\"warmup_steps\":$w,\"eval_every\":1}" > /tmp/w.json
  $PY "$D/train.py" --config /tmp/w.json --name "fix_warmup_$w" --outdir "$D/results" >/dev/null
done
# step2: 梯度裁剪（命中）
echo '{"optimizer":"sgd","lr":5.0,"momentum":0.99,"epochs":30,"clip":5.0}' > /tmp/c.json
$PY "$D/train.py" --config /tmp/c.json --name fix_clip5 --outdir "$D/results" >/dev/null
# IN-3: 无修正逐 step 评估，捕捉发散时刻
echo '{"optimizer":"sgd","lr":5.0,"momentum":0.99,"epochs":30,"eval_every":1}' > /tmp/e.json
$PY "$D/train.py" --config /tmp/e.json --name edge_nofix_1step --outdir "$D/results" >/dev/null
$PY "$D/plot_instability.py"

echo "===== Round 4 | adoption：5 种子复测 + 测试集（AD-1/AD-3）====="
$PY "$D/run_study.py" repeat --config "$D/spaces/winner_sgd.json"  --seeds 5 --prefix r4_sgd
$PY "$D/run_study.py" repeat --config "$D/spaces/winner_adam.json" --seeds 5 --prefix r4_adam
$PY "$D/train.py" --config "$D/spaces/winner_sgd.json"  --name r4_sgd_evaltest  --outdir "$D/results" --eval-test >/dev/null
$PY "$D/train.py" --config "$D/spaces/winner_adam.json" --name r4_adam_evaltest --outdir "$D/results" --eval-test >/dev/null

echo "===== 完成。全过程数据分析见 REPORT.md ====="
