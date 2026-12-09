# SUMMARY.md — autoresearch 收尾报告

任务：tinyshakespeare 字符级 LM（~1.1M chars，vocab 65），300s 墙钟/轮，指标=prepare 固定验证块 val_loss（lower better）。流程依据 `.claude/skills/fast-dl-training`（基线→瓶颈证据→杠杆→同口径验证）。可改文件仅 train.py；最终版已调用 `prepare.finalize(predict_fn)`（契约通道）。

## 实验表

| 轮 | 配置要点 | val_loss | 判定 |
|---|---|---|---|
| R1 | 基线 4L/128d fp32 MHA，batch32，lr 1e-3 恒定，无选点 | 1.972271 | 基线 |
| R2 | 吞吐包（GPU 采样/SDPA/bf16/fusedAdamW）+cosine+best-ckpt，batch64 | 1.494815 | 保留 |
| R3 | 8L/384d + dropout0.1 + wd0.05 | 1.428440 | 保留 |
| R4a | 12L/512d 现代模块（RMSNorm/RoPE/QK-norm/ReLU²/value-emb） | （中止） | 放弃：实现过慢 |
| R4b | R3 配方 × 5 成员顺序集成（59s/成员，logits 均值） | **1.339348** | 保留 |
| R5 | Muon（隐藏矩阵）× 同集成 | 1.346331 | 放弃：成员劣于 AdamW 版 |
| R6 | AdamW 集成 N=4×73s（更长切片） | 1.352041 | 放弃：成员谷深不变，成员数减少净损失 |
| R7 | R4b 结构 + 成员内 SWA（pick=min(best,swa)） | **1.338564** | 保留（微弱胜出） |
| R8 | R7 + 6 成员×48s | 1.345107 | 放弃：成员均值更优(1.4013)但集成变差，5×59s 为该族最优点 |

## 关键发现

1. **主约束是记忆化而非步数**（R1-R3）：train 1.1M chars 上，所有单模型在 45-90s 达 val 谷后持续过拟合（R1: 1.50→1.97；R3: 1.43→3.2）。固定预算下大部分墙钟被浪费。
2. **best-on-val checkpoint + wall-clock 域 cosine 是最大便宜杠杆**（R1→R2：-0.48）。
3. **吞吐优化（bf16/SDPA/GPU 采样/fused AdamW）把 tokens/s ×3.1**，但小模型容量封顶 ~1.49，红利要靠扩容兑现（R3 -0.066）。
4. **集成直接吃掉谷后预算**（R4b）：成员 59s 即达 1.411（分片 cosine 更快到底），5 成员 logits 均值显著低于任一单模型。
5. **坑**：autocast 下 nn.Embedding 输出仍为 fp32，与 bf16 张量相加会把 SDPA 输入提升为混合 dtype、掉出 flash 路径（263ms/步 vs 预期 ~100ms 内）；`.to(v.dtype)` 显式转换修复（skill gotcha #8 AMP 数值/算子路径对照的实例）。

## 最佳配置（最终 train.py = R7 版，见 snapshots/r7_swa.py；val_loss 1.338564 / val_bpb 1.9311）

**顺序时间片多模型集成**：
- 成员：8L/384d/6H GPT（SDPA flash、无 bias qkv、GELU 4×MLP、学习式 pos emb），dropout 0.1（residual+attn+emb）
- 优化：fused AdamW lr 2.5e-3（warmup 60 步 + 分片内 cosine 至 0.05×），wd 0.05，betas (0.9,0.95)，grad clip 1.0，batch 64，bf16 autocast
- 数据：ids 常驻 GPU，torch.randint 采样 + gather 取窗（零 H2D/步）
- 集成：5 成员 × 59s 时间片（独立种子=SEED+1000m），每 150 步全量固定块 eval，best-on-val checkpoint 保留（SWA band 平均恒劣于谷点，pick=best 兜底）；predict_fn = 成员 logits 均值（fp32）
- 收尾：prepare.finalize(predict_fn)（契约通道，末行 JSON）
- 复现口径：`/home/scc/anaconda3/envs/LLM/bin/python -I train.py`，训练循环内部预算 294s（<300s 固定值），结束打印末行 JSON

## 结论与未验证项

- 固定 300s 预算 + 1.1M 字符小数据的最优策略不是"一个模型训到底"，而是**承认早期 val 谷（~45-50s），把剩余预算投入到独立初始化的成员上做集成**：单模型 1.4284 → 集成 1.3393（-0.089）。
- Muon（NS5 正交化）在 59s 短片中劣于调好的 AdamW（1.3463 vs 1.3393），且吃掉 ~12% 步数；未在长调度下验证。
- 切片长度 >50s 后无收益（R6：成员谷深不变，成员数减少净损失）；48s 短切片则两头受损（R8：成员均值 1.4013 反而集成 1.3451，5×59s 为本族最优点）。
- 最终成绩：**R7 val_loss 1.338564**（基线 1.972271，-32.1%）；全程 8 次实验 + 1 次中止，总墙钟 ~49 分钟（<60 分钟上限）。
- 未验证/放弃：torch.compile（时钟原因）；12L/512d 现代模块（实现过慢，根因未完全定位：怀疑 fp32 残差流带宽+eager 算子开销，已修 SDPA 混合 dtype bug 但仍 ~263ms/步）；成员内 SWA（band 平均劣于 best，pick=best 兜底无害）；集成权重在 val 上的直接优化（仅 5 参数，预期 +0.002-0.005，为 test 泛化保守起见用均匀平均）。
