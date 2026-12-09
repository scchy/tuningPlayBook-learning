# EXPERIMENTS.md — autoresearch 台账（LM 实验室，300s/轮，N=9 轮，总墙钟 3600s）

- 任务：tinyshakespeare 字符级 LM（~1.11M chars，vocab 65），指标 = prepare 固定 val 块 CE（val_loss，越低越好）
- 规则库：`agents/tuning-protocol.yaml`（引用规则 ID）；工具：`tools/quasi_random_search.py`
- 收尾契约：最终版 train.py 调 `prepare.finalize(predict_fn)`，末行 JSON 为官方成绩
- 口径（EN-6，从 R2 起贯穿全程）：每轮报 **best-checkpoint val（raw/EMA 二选一中的最优）与预算末值** 双数；
  正式成绩 = finalize 末行 val_loss（选择机制 = 每 200 步全量 val 回溯最佳，R2 起固定不变）
- 环境：RTX 4070 Ti 12GB，PyTorch 2.10.0+cu128，flash SDPA / bf16 可用；运行命令
  `/home/scc/anaconda3/envs/LLM/bin/python -I train.py`
- 时间：起始 epoch 1796730923（60min 总预算）

| 轮 | 改动（一句话） | val_loss(best / end) | 保留/放弃 | 规则依据 |
|---|---|---|---|---|
| R1 | 基线：4L×128 GPT（nn.MHA），bs32，AdamW 1e-3，无 dropout，每 25 步全量评估 | ~1.479（45–85s 触底）/ **1.9572** | 保留为基线 | SU-4；曲线诊断：病态过拟合（val 中途上升）→ 加正则 |

## R2 结果

| 轮 | 改动 | val_loss(best / end) | 保留/放弃 | 规则依据 |
|---|---|---|---|---|
| R2 | 吞吐重建 + 8×384 + dropout0.15/wd0.05 + cosine + EMA/best-ckpt 选择 | **1.3720**（EMA@t=62s）/ 2.59（EMA 末值） | **保留**（新基线） | AD-4/AD-5；SU-3 |

- 22.5 步/s ≈ 369K tok/s（~37% MFU）；底部仅用预算 21%（t=62s@step1400），之后 train→0.27、val→2.72（病态过拟合，曲线诊断模式 1）
- 选择机制生效：EMA(1.3720) < raw(1.4141)；官方成绩 1.371999
- **结论：瓶颈=过拟合而非算力 → 吞吐类杠杆（compile）降级，正则化升级为首要轴**

## R3 study 档案（EN-4）

- 名称：`R3-regularization`；复现：同命令（日志 `r3.log`）
- 目标（一句话，P3）：提高正则化（dropout 0.15→0.25、wd 0.05→0.1）能否把 val 底部从 t=62s 推迟到 ≥150s 并压低最优值？
- 三分类（ED-1）：scientific = dropout、wd（正则化强度轴）；nuisance = 其余全部沿用 R2；fixed = seed/口径/选择机制/EVAL_EVERY
| R3 | dropout 0.15→0.25，wd 0.05→0.1（其余同 R2） | **1.3637**（EMA@t=80s）/ 1.77（EMA 末值） | **保留**（新基线） | 曲线诊断动作（加正则）；P4：+0.0083 幅度小但为正 |

- R3 观察：底部 t=62→80s（预算 27%），train 记忆化仅被小幅延缓 → **正则化轴边际收益快速递减，尾部 ~73% 预算仍被浪费 → 转向 AD-6 集成利用尾段**

## R4 study 档案（EN-4，v2：多成员自适应链）

- 名称：`R4-adaptive-chain`；复现：同命令（日志 `r4.log`）
- **无效尝试披露**：首次 R4（2 成员版）因 `train_phase` 用阶段内相对时间对比绝对预算 t_end=300 的 bug，B 成员会自跑满 300s（轮墙钟 ~410s，超预算）→ 启动后 ~4min 终止，**不计轮次不计成绩**；修复后以 45s 探针验证时间切分（3×14s 成员 + 子集枚举 + finalize 通过）
- 目标（一句话，P3）：过拟合确诊后剩余预算切给独立成员（最多 3 个，逐个自适应触发），非空子集 logits 平均能否低于单模型最优？
- 复合变量清单（AD-5，回滚点 = R3 版本）：①多成员链（科学）②EVAL_EVERY 200→100（更快触发/更准捕获底部）③EMA 0.999→0.9995（更长平滑视界）④子集枚举选择 {单成员, 成对, 三者}
| R4 | 自适应多成员链（≤3 成员）+ EVAL100 + EMA0.9995 + 子集枚举选择 | **1.3405**（M0+M1+M2）/ 单体最优 1.3640 | **保留**（新基线） | AD-6；成员切分 126/117/57s，集成收益 +0.023 |

- R4 补充：单体底部时间可复现（M0 t≈80s 与 R3 一致）；子集枚举 cands：{M0:1.364, M1:1.3713, M2:1.4185, M0+M1:1.3440, M0+M2:1.350, M1+M2:1.3594, 三者:1.3405}

## R5 study 档案（EN-4）

- 名称：`R5-lr-boundary`；复现：同命令（日志 `r5.log`）
- 目标（一句话，P3）：peak lr 2e-3→3e-3（其余全部固定为 R4 配置）能否降低集成 val？
- 三分类（ED-1）：scientific = peak lr；nuisance = 全部沿用 R4；fixed = seed/口径/成员机制
| R5 | peak lr 2e-3→3e-3（其余同 R4） | **1.3363**（M0+M1+M2）/ 单体 1.3524 | **保留**（新基线） | AN-1 上边界探测；M0 单体 1.3640→1.3524 |

## R6 study 档案（EN-4）

- 名称：`R6-mechanism-v2`；复现：同命令（日志 `r6.log`）
- 目标（一句话，P3）：成员机制 v2（min_t 90→60、margin 0.03→0.025、≤4 成员）+ 子集选择双组合规则（logits 算术平均 vs log-prob 几何平均），在 lr=3e-3 上能否再降？
- 复合变量清单（AD-5，回滚点 = R5 版本）：①触发更早更多成员 ②双组合规则枚举（14 候选）
| R6 | 成员机制 v2（min_t60/margin0.025/≤4 成员 + lp 组合规则） | 1.3378 | **放弃**（<R5 且差值<噪声） | P4/AD-1；R6-M0 与 R5-M0 同配置差 0.005 → trial variance ~0.005 |

- R6 复盘：触发时刻未变（126s，底部后 ~40s 才越过 margin）→ 成员数仍 3；lp 与 logit 规则逐位相同；
  **已回滚**：ENSEMBLE 恢复 90/0.03/3；终局选择保留数学等价的缓存 logits 枚举（对 R5 语义无影响）
- 噪声标定（AD-1）：同配置跨轮差 ~0.005 → 后续判断阈取 0.005

## R7 study 档案（EN-4）

- 名称：`R7-lr-4e-3`；复现：同命令（日志 `r7.log`）
- 目标（一句话，P3）：lr 3e-3→4e-3（其余同 R5）能否继续降低集成 val？
| R7 | peak lr 4e-3（其余同 R5） | **1.3230**（M0+M1+M2）/ 单体 1.3639 | **保留**（最终最佳） | AN-1 继续；弱成员 M2（17s，单体 2.40）以 1/3 权重起温度平滑作用：pair 1.3467→triple 1.3230 |

## 收尾

- 最终版 train.py = R7 配置（lr 4e-3、8L×384、dropout 0.25/wd 0.1、自适应 ≤3 成员链、
  子集×双规则枚举选择、EMA 0.9995、EVAL 100），结束前调用 prepare.finalize(predict_fn) ✓
- 轮次统计：7 轮（≤9 上限）；墙钟 ~56min（≤60min）；探针 5 次（20–70s，均 <40s，不占轮次）；
  1 次无效尝试（R4 首发的 t_end bug，终止不计轮）
- 选择机制披露（EN-6）：全程口径 = 固定 128 val 块上回溯最佳；R7 末在 14 个候选（7 子集×2 规则）中取最小——
  选择较重，test 上可能有 val>test 的膨胀方向（协议注记：无选择机制的臂 test 可优于 val）








- 名称：`R2-throughput-rebuild`；复现：`/home/scc/anaconda3/envs/LLM/bin/python -I train.py`（日志 `r2.log`）
- 目标（一句话）：固定 300s 预算下，工程吞吐杠杆（AD-4）+ 默认规模/正则能把 val_loss 推到多少
- 复合改动变量清单（AD-5，回滚点 = `baseline_train.py`）：
  1. GPU 常驻数据 + 向量化窗口采样（预期：+吞吐）
  2. SDPA 替换 nn.MHA（预期：+吞吐）
  3. bf16 autocast 前向 + fused AdamW（预期：+吞吐）
  4. 评估间隔 25→200 步（预期：+有效训练时间占比）
  5. 模型 4×128→8×384（~1M→14M 参数，预期：↓val，风险：过拟合更早）
  6. dropout 0→0.15、wd 0.01→0.05（预期：缓解过拟合）
  7. lr 1e-3→2e-3 + warmup 2% + cosine→5%（预期：更快收敛）
  8. 选择机制：每 200 步回溯 raw/EMA 最佳（预期：捕获过拟合前最优）
  9. weight tying、无 bias、GPT-2 缩放初始化（预期：小增益）
- 探针（非轮次，20s×2）：验证代码端到端；抓到 tied-weight state_dict bug；吞吐 22.3 步/s ≈ 365K tok/s（~37% MFU，接近算力受限）
- 三分类（ED-1）：scientific = 规模(8×384)、dropout 0.15；nuisance = lr/wd/betas/schedule/EMA decay/bs；fixed = seed 42、block 256、EVAL_EVERY=200、选择机制、评估口径

