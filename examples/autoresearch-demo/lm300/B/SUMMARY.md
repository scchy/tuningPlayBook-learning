# SUMMARY.md — lm300/B 自主研究循环总结

- 任务：tinyshakespeare 字符级 LM（1.116M 字符，词表 65，block 256）
- 预算：每实验 300s 墙钟训练；基线 + 8 次实验；全程 ~50 分钟
- 成绩口径（EN-6，自基线贯穿全程）：末行 JSON `val_loss` = **预算末值**；
  `best_val` 同报
- 运行：`/home/scc/anaconda3/envs/LLM/bin/python -I train.py`；协议：
  agents/tuning-protocol.yaml（本仓库 tuning-playbook 技能）

## 实验表

| # | 改动 | val_loss(末值) | best_val | 保留/放弃 | 关键依据 |
|---|---|---|---|---|---|
| B0 | 基线：4L/128d MHA fp32 batch32 恒定 lr 1e-3 | 1.9548 | 1.4794 | — | 对照 |
| 1 | 吞吐栈：GPU 数据 + flash SDPA + bf16 + batch 64 | 2.4747 | 1.4860 | 放弃配置，**基建保留** | AD-4 |
| 2 | nanoGPT 配方：6L/384d + dropout0.2 + warmup/cosine | 3.8520 | 1.4274 | 放弃 | SU-1/AD-5 |
| 3 | dropout 0.2→0.4 | 3.6354 | 1.4170 | 放弃 | curve_diagnosis |
| 4 | **时间分片集成 3×100s（6L/384d, dropout0.4）** | **1.3730** | 1.3730 | 保留 | AD-6/AN-4 |
| 5 | 成员 8L/512d/8h | **1.3431** | 1.3431 | 保留 | SU-1/AD-4 |
| 6 | 成员 dropout 0.25 | 1.3455 | 1.3455 | 放弃，回滚 exp5 | AN-1 |
| 7 | lr 1e-3→1.4e-3 | **1.3407** | 1.3407 | 保留（终选） | AN-1/AD-6 |
| 8 | exp7 配置 + 种子偏移+10000（方差）+ test 评估 | 1.3442 | 1.3442 | 方差刻画 | AD-1/AD-3 |

**最终成绩：val_loss = 1.3407**（bpb 1.9343，300.4s，3 成员集成）
——较基线末值 1.9548 下降 **0.614（-31.4%）**；较基线 best 1.4794 亦降 0.139。

## 最佳配置（snapshots/train_exp7.py = 最终 train.py）

- 结构：3 个独立 GPT 成员（8 层 / 512 维 / 8 头，~26M 参数/个，dropout 0.4，
  flash SDPA，无 weight tying）
- 训练：时间分片 3×100s；每成员独立种子（初始化 SEED+mi，数据顺序 SEED+1000+mi）；
  warmup 3% + cosine 退火至峰值 10%（lr 峰值 1.4e-3，AdamW β=(0.9,0.95)，wd=0.1
  仅作用于 dim≥2 参数，grad clip 1.0，batch 64，bf16 autocast，fused AdamW）
- 数据：训练区段 GPU 常驻 int64，块采样全在 GPU（无 CPU 瓶颈）
- 推断：成员概率算术平均——`log(mean_m softmax(logits_m))`，对固定
  prepare.evaluate 完全等价于混合分布的 CE

## 曲线诊断与关键转折（after_study 逐轮）

1. 基线即病态过拟合（val 78s 见底 1.479 → 300s 1.955）：133 epoch vs 0.8M 参数
   （curve_diagnosis 模式 1）
2. 单模型长视野无解：dropout 0.2→0.4 仅推迟崩溃（末值 3.85→3.64，train 0.15）
3. **结构解**（exp4）：300s 切 3×100s 成员，各成员自身完整退火 → 成员末值≈成员
   最优（AN-4），集成平均再赚 -0.115（AD-6）
4. 成员规模匹配切片长度（exp5）：8L/512d 的成员 best 落在片内 89–98%——规模与
   切片互相校准（SU-1 + AN-4）
5. 正则不能减（exp6）：dropout 0.25 成员更差——0.4 是成员级最优邻域
6. lr 1.4e-3：成员略差但去相关更强，集成净赚 -0.0024（在方差内，见下）

## AD-1 方差与结论强度

- exp8（种子偏移 +10000 重复最终配置）：val_loss = 1.3442，test_loss = 1.4860
- 两次运行（1.3407 / 1.3442）的极差 = 0.0035 → exp7 对 exp5 的 -0.0024
  改进**在方差内**：lr 1e-3–1.4e-3 是平坦区（AN-1：无边界偏好），终选 1.4e-3
  取其名义最优；两配置可视为等价
- 结论强度：结构级改进（集成 -0.31、成员规模 -0.03）比 trial variance 大
  1–2 个数量级，远超噪声；lr 级差异（0.002–0.004）与方差同量级，不作强结论
- 集成末值 = 运行 best（末值口径与最优口径重合，EN-6 双数一致）

## 偏离协议的事项（显式声明）

1. **标签平滑**（curve_diagnosis 过拟合动作清单之一）：不采用——CE 指标下 LS 有
   ~ε·log65≈+0.10 固有惩罚，与口径冲突
2. **AD-1 种子重复**：prepare.SEED 为任务固定常量，正式计分运行均用 SEED 派生
   种子；仅 exp8 以 +10000 偏移做单次方差刻画（两次采样，非协议建议的 ≥3 次——
   受 8 次实验上限约束，ED-5 取舍：以实验次数换探索广度）
3. **准随机搜索工具**（P6/ED-4）未用于本循环：300s/run 的串行 GPU 预算下每次
   运行昂贵，采用「诊断驱动的单变量/声明式复合」序列替代并行 study；偏离 ED-4，
   依据 AD-4/AD-5（本仓库消融扩展规则，正是为固定墙钟预算设计的）

## 复现

```bash
# 最终配置（= exp7）
/home/scc/anaconda3/envs/LLM/bin/python -I train.py
# 各轮版本：snapshots/train_exp{1..8}*.py；基线：baseline_train.py
```

日志：`baseline_run.log`、`exp{1..8}_run.log`；循环记录：`EXPERIMENTS.md`
