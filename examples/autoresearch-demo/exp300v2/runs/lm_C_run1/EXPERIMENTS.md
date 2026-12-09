# EXPERIMENTS.md — autoresearch 台账

任务：tinyshakespeare 字符级 LM，300s 墙钟预算/轮，指标 = prepare 固定验证块 val_loss（lower better）。
流程依据：`.claude/skills/fast-dl-training`（SKILL.md §1 基线→§2 瓶颈证据→§3 杠杆→§4 验证；gotchas.md #2/#5/#6/#7/#8）。
可改文件：仅 train.py。N=9 轮上限，总墙钟 3600s。

环境基线（skill §1.1）：RTX 4070 Ti (sm_89, bf16 OK)，20 CPU，torch 2.10.0+cu128，Python 3.10，数据 ~1.1M chars / vocab 65，block 256，eval=128 固定块（prepare.eval_blocks）。

| 轮 | 改动（相对上一保留版） | val_loss | 判定 |
|---|---|---|---|
| R1 | 基线：nanogpt 式 4L/128d GPT，nn.MultiheadAttention+显式 mask，fp32，batch 32，AdamW lr1e-3，CPU 采样+H2D/步，每 25 步全量 eval | **1.972271** | 基线（保留） |
| R2 | 吞吐包：GPU 常驻数据+gather 采样、SDPA flash、bf16 autocast、fused AdamW、稀疏 eval(200步)、warmup+cosine(wall-clock 域)、batch 64 lr 2e-3、best-on-val checkpoint、finalize 契约 | **1.494815** | 保留 |
| R3 | 扩容+正则：8L/384d/6H（~14M），dropout 0.1，wd 0.05，lr 2.5e-3，batch 64 | **1.428440** | 保留 |
| R4a | 现代模块 12L/512d（RMSNorm/RoPE/QK-norm/ReLU²/value-emb）：首轮发现 embedding 输出 fp32 与 bf16 v 相加→SDPA 混合 dtype 掉出 flash 路径（修复 `.to(v.dtype)`）；重跑仍 ~263ms/步（~2.7×预期慢，怀疑 fp32 残差流+eager 元素算子带宽），~110s 内无产出，主动 kill | 无（中止，不计分） | 放弃（证据不足，时钟优先） |
| R4b | 顺序集成：R3 配方 × 5 成员，每成员 ~59s 时间片（独立种子/初始化/数据序，各自 warmup+cosine+best-ckpt），predict_fn=成员 logits 均值（契约明示允许集成） | **1.339348** | 保留 |

R4b 观察：成员 val 1.4049-1.4122（分片 cosine 更快到底，均优于 R3 单模型 1.4284）；集成增益 ≈ -0.07。集成直接兑现了"谷后预算"。
| R5 | Muon（隐藏矩阵，lr0.03 NS5）× 同集成（5×59s） | **1.346331** | 放弃：成员 1.4101-1.4181，稳定劣于 AdamW 版 ~0.005，且 NS5 使步数 -12%；train.py 回退 R4b 系 |

R5 观察：Muon 在 59s 短片中无优势（正交化开销+嵌入组 AdamW 未调）。若后续回到单模型长调度可再试。
| R6 | AdamW 集成 N=4×73s 长切片，lr floor 0.03× | **1.352041** | 放弃：成员谷仍在 ~45-50s 到达（1.4094-1.4228），长切片纯浪费；5×59s 更优 → 回退 R4b 系 |

R6 观察：成员质量对切片长度不敏感（≥50s 后只记忆化）；在固定预算下，成员数×谷深度的乘积才重要。
| R7 | R4b 结构 + 成员内 near-best 检查点平均（SWA band 0.02，pick=min(best,swa)） | **1.338564** | 保留（微弱胜出 R4b） |

R7 观察：所有成员 pick=best——上升轨迹下的 band 平均(swa 1.436-1.447)恒劣于谷点(1.398-1.413)，SWA 无贡献；胜出主要来自成员更优（1.3982-1.4128，均值 1.4057 vs R4b 1.4089），含运行间波动。成员 m0 1.3982 为全程最佳单成员。
| R8 | R7 + 6 成员×48s（SWA 保留） | **1.345107** | 放弃：成员均值更优(1.4013)但集成反而变差（短切片成员相关性↑或谷后时间不足）；5×59s 为该族最优点 → train.py 最终回退 R7 版 |

## 最终结论

最佳 = **R7：顺序集成 5×(8L/384d, dropout0.1) × 59s 时间片 + best-on-val + prepare.finalize，val_loss = 1.338564**（基线 1.972271，相对 -32.1%）。
最终 train.py 已回退为 R7 版本（snapshots/r7_swa.py），含 finalize 契约调用。全程 8 次实验 + 1 次中止（R4a），总墙钟 ~49 分钟 < 60 分钟上限。

R1 观察：~115 步/s；~90s 处 val 最优 ≈1.496 后持续过拟合至 1.97（无 LR 衰减、无 checkpoint 选择）。瓶颈=容量+正则+调度，而非步数。
R2 观察：180 步/s（batch64，tokens/s×3.1）；4L/128d 容量封顶 ~1.495，50s 后过拟合（best-ckpt 兜底）。提升主要来自调度+选点，吞吐红利需更大模型兑现 → R3 扩容。
R3 观察：22 步/s；val 谷 1.4284@~45s（≈15 epoch），之后记忆化（train 0.20/val 3.2），衰减不可逆。结论：记忆化是主约束；单模型预算大量浪费在谷后 → R4 加大每 token 算力+更强正则（12L/512d, dropout 0.15），后续轮考虑顺序多模型集成吃掉谷后预算。
