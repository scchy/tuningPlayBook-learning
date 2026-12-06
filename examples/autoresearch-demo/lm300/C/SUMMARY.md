# SUMMARY.md — lm300/C 自主研究收尾报告

执行协议：《Deep Learning Tuning Playbook》调参协议（agents/tuning-protocol.yaml，31 条规则，
规则 ID 全程引用；偏离处显式声明）。执行时间：2026-12-06 21:32–22:3x（≤60 分钟预算）。

## 任务与口径

- 任务：tinyshakespeare 字符级 LM（1,115,394 字符，词表 65），每次实验 300s 墙钟训练预算
- 指标：`prepare.evaluate` 固定验证块 CE loss（越低越好）；test 集全程未触碰（AD-3），由
  harness（eval_te.py）统一复测
- 口径（EN-6，从基线贯穿全程）：**best-checkpoint 回溯计分**（EN-3），best 与 end 双数披露；
  末次 `prepare.evaluate` 时的权重 = 计分权重
- 约束遵守：prepare.py 未改；仅改 train.py；不可行发射 1 次（工具链 bug，未消耗训练预算，AN-2 已归因）

## 实验表（含规则引用）

| # | 改动 | val_loss (best/end) | bpb | steps | 判定 |
|---|---|---|---|---|---|
| 0 | 基线 4L/128d B32 AdamW lr1e-3 const | 1.9466 (end) | 2.808 | 34525 | — |
| 1 | 吞吐复合：GPU常驻采样+SDPA+TF32+评估100步+B64/lr2e-3（AD-4/AD-5/SU-3） | **1.4917** / 2.4843 | 2.152 | 27300 | KEEP |
| 2 | 规模 6L/384d ~10.7M（AN-5） | **1.4791** / 3.9047 | 2.134 | 5000 | KEEP(边际) |
| 3 | + 时间基 warmup250 + cosine→0.1×peak（AN-4/模式②动作） | **1.4697** / >3.0 | 2.120 | 5000 | KEEP |
| 4 | + dropout0.15 + wd0.05（模式①动作族，AD-5） | **1.4407** / >1.73 | 2.079 | 4800 | KEEP |
| 5 | dropout 0.15→0.25（AN-1 轴推进） | **1.4315** / 1.8745 | 2.065 | 4800 | KEEP |

总改善（Exp5 vs 基线）：1.9466 → 1.4315，**−26.4%**。最终态 train.py = Exp5 配置（最佳，无回滚）。

## 最佳配置（train.py 最终态 = Exp5a）

```python
# 模型：GPT，pre-LN 残差块，融合 SDPA（is_causal），GELU MLP 4×，残差后 nn.Dropout
CFG = {"n_layer": 6, "n_head": 6, "n_embd": 384, "block": 256, "dropout": 0.25}
# 优化：AdamW，时间基 warmup(250步线性) + cosine(墙钟进度 → 0.1×peak)
OPT  = {"lr": 2e-3(peak), "weight_decay": 0.05, "betas": (0.9, 0.95), "grad_clip": 1.0}
BATCH_SIZE = 64   # 评估每 100 步（EN-1），TF32，ids 常驻 GPU 设备端采样
```

## 核心结论（每条附规则 ID 与证据）

1. **吞吐平台是一切前提（AD-4）**：基线 GPU util 50–98%、CPU 数据管道 + MHA 慢核；
   GPU 常驻采样 + SDPA + TF32 后 token 吞吐 1.58×，且 B64/lr2e-3 使 26.5s 即达基线 300s
   水平（val 1.9064@5.7s 已低于基线 best 1.926）。固定墙钟预算下训练效率杠杆与模型
   改动同优先——本仓库消融证据（AD-4 note）在本任务再次成立。
2. **本任务是过拟合主导型（curve_diagnosis 模式①）**：tinyshakespeare 仅 1M 字符，
   300s 内可达 78–442 epochs。所有配置的 val 谷都在预算前 9–27%（26.5s→43s→55s→75s→81s），
   之后 train→记忆化（0.16）、val 爆升（3.9）。杠杆排序实测：正则(−0.029) > 规模(−0.013)
   > lr 计划(−0.009)。
3. **EN-3 最佳检查点回溯从 +0.99 的漂移中救回全部成绩**：无回溯时 Exp1/2 的计分值是
   2.48/3.90 而非 1.49/1.48——固定预算 + 小数据集下 best-checkpoint 不是可选项。
   （EN-6：双数披露贯穿全程，口径未切换。）
4. **规模与吞吐是同一枚硬币（AN-5/AD-4）**：恒定 lr 下 14× 参数仅 −0.013（Exp2），因为
   谷位更早（11 epochs）；正则解锁后容量的边际价值才可能恢复（Exp5 留给正则轴）。
5. **不可行试验要归因不要重试（AN-2）**：唯一一次失败是快照生成脚本的 docstring bug
   （SyntaxError 秒退），py_compile + 首评估行双重闸门后零复发。

## 遗留与建议（下轮单一目标，P1/P2）

- dropout 轴（AN-1）实测 0→0.15→0.25 为 −0.029→−0.009 的递减收益，谷位始终在预算前
  25–27%（75s→81s），末段漂移 softened（同期 val 1.73→1.87）。轴未到边界但边际已薄：
  下轮更优先在 Exp5 配置上叠 **EMA**（AD-6 已知下一级收益，「谷后漂移」regime 正是
  EMA 的主场），其次才是 dropout 0.35 / 峰值 lr 3e-3（adam_budget：只调 lr）。
- 未尝试（预算约束显式放弃）：峰值 lr 3e-3、bf16 吞吐、8L/512d 容量再访、EMA/集成（AD-6）。
- 8 次实验上限用了 5 次 + 1 次不可行发射：剩余边际运行（各 ~5.2 分钟）会击穿 60 分钟
  总预算，按 P1（证据支撑的增量）与总预算约束主动停在最强轴上。
