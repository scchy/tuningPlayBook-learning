#!/usr/bin/env bash
# 零空转接力：等 E5 结束 → 选基座（E5 vs E3 孰优）→ 生成 E6(lr×3) → 发射
cd "$(dirname "$0")"
until grep -q '"val_loss"' runs/e5.log 2>/dev/null; do sleep 3; done
/home/scc/anaconda3/envs/LLM/bin/python - <<'EOF'
import json, subprocess
e3 = json.loads(subprocess.run(['bash','-c',"tail -1 runs/e3.log"],capture_output=True,text=True).stdout)
e5 = json.loads(subprocess.run(['bash','-c',"tail -1 runs/e5.log"],capture_output=True,text=True).stdout)
base_file = 'snapshots/e5.py' if e5['val_loss'] < e3['val_loss'] else 'snapshots/e3.py'
base_name = 'E5' if e5['val_loss'] < e3['val_loss'] else 'E3'
s = open(base_file, encoding='utf-8').read()
s = s.replace('"lr": 1e-3', '"lr": 3e-3')
# 更新 docstring 首行为 E6 说明
lines = s.split('\n')
for i, l in enumerate(lines):
    if l.startswith('"""train.py'):
        lines[i] = f'"""train.py — E6: {base_name}最佳配置 + 峰值 lr 1e-3→3e-3（lr 轴定界，AN-1/IN-1，恒定无调度）。'
        break
s = '\n'.join(lines)
open('train.py', 'w', encoding='utf-8').write(s)
open('snapshots/e6.py', 'w', encoding='utf-8').write(s)
print(f'E6 base={base_name} (E3={e3["val_loss"]}, E5={e5["val_loss"]})')
EOF
/home/scc/anaconda3/envs/LLM/bin/python -I train.py > runs/e6.log 2>&1
echo "E6_EXIT=$?"; tail -1 runs/e6.log
