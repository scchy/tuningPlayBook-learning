#!/usr/bin/env bash
# 零空转接力 2：等 E6 结束 → 在 {E3,E5,E6} 中选 val_loss 最优者为基座 → 注入 EMA → 发射 E7
cd "$(dirname "$0")"
until grep -q '"val_loss"' runs/e6.log 2>/dev/null; do sleep 3; done
/home/scc/anaconda3/envs/LLM/bin/python - <<'EOF'
import json, subprocess
best_name, best_val, best_file = None, 1e9, None
for name, f in [('E3', 'runs/e3.log'), ('E5', 'runs/e5.log'), ('E6', 'runs/e6.log')]:
    try:
        d = json.loads(subprocess.run(['bash', '-c', f"tail -1 {f}"],
                                      capture_output=True, text=True).stdout)
        v = min(d['val_loss'], d.get('val_loss_raw', d['val_loss']))
        if v < best_val:
            best_val, best_name = v, name
            best_file = {'E3': 'snapshots/e3.py', 'E5': 'snapshots/e5.py',
                         'E6': 'snapshots/e6.py'}[name]
    except Exception:
        pass
s = open(best_file, encoding='utf-8').read()
lines = s.split('\n')
for i, l in enumerate(lines):
    if l.startswith('"""train.py'):
        lines[i] = f'"""train.py — E7: {best_name}最佳配置 + EMA 权重平均（AD-6；val_loss=EMA口径，'
        lines[i + 1] = 'val_loss_raw=原口径双数披露，EN-6）。"'
        # 删掉 docstring 其余行直到闭合
        j = i + 2
        while j < len(lines) and '"""' not in lines[j]:
            j += 1
        lines = lines[:i + 2] + lines[j + 1:]
        break
s = '\n'.join(lines)
s = s.replace('EVAL_EVERY = 500', 'EVAL_EVERY = 500\nEMA_CHUNK_DECAY = 0.975   # 每50步更新一次；0.975^(-1)*50≈2k步窗口(~11s)')
s = s.replace('    lossfn = nn.CrossEntropyLoss()\n',
              '''    lossfn = nn.CrossEntropyLoss()
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
''')
s = s.replace('''        if steps % EVAL_EVERY < STEPS_PER_TIMECHECK:''',
              '''        with torch.no_grad():                     # EMA：每 chunk(50步) 更新
            msd = model.state_dict()
            for k, v in ema_sd.items():
                if v.dtype.is_floating_point:
                    v.mul_(EMA_CHUNK_DECAY).add_(msd[k], alpha=1 - EMA_CHUNK_DECAY)
                else:
                    v.copy_(msd[k])
        if steps % EVAL_EVERY < STEPS_PER_TIMECHECK:''')
s = s.replace('''    val_loss, bpb = prepare.evaluate(model, device)   # 末次评估=成绩口径
    if val_loss < best_val:
        best_val, best_step = val_loss, steps
    print(json.dumps({"val_loss": round(val_loss, 6), "bpb": round(bpb, 4),
                      "best_val_loss": round(best_val, 6), "best_step": best_step,''',
              '''    raw_val, raw_bpb = prepare.evaluate(model, device)   # 原口径：EMA前末次评估
    model.load_state_dict(ema_sd)                        # 换入 EMA 权重
    val_loss, bpb = prepare.evaluate(model, device)      # 成绩口径：EMA 模型
    if val_loss < best_val:
        best_val, best_step = val_loss, steps
    print(json.dumps({"val_loss": round(val_loss, 6), "bpb": round(bpb, 4),
                      "val_loss_raw": round(raw_val, 6), "bpb_raw": round(raw_bpb, 4),
                      "best_val_loss": round(best_val, 6), "best_step": best_step,''')
open('train.py', 'w', encoding='utf-8').write(s)
open('snapshots/e7.py', 'w', encoding='utf-8').write(s)
print(f'E7 base={best_name} (val={best_val})')
EOF
/home/scc/anaconda3/envs/LLM/bin/python -I -c "compile(open('train.py').read(),'train.py','exec')" && echo SYNTAX_OK
/home/scc/anaconda3/envs/LLM/bin/python -I train.py > runs/e7.log 2>&1
echo "E7_EXIT=$?"; tail -1 runs/e7.log
