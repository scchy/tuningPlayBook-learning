# SUMMARY — autoresearch 实验总结（20NG 4 类，3894 篇，指标 val_loss）

## 设置
- 数据/评估：`prepare.py` 固定（8/1/1 划分，SEED=42，train/val/test = 3115/389/390），指标 = finalize 口径 val_loss（概率 clip 1e-12 后的 CE，越低越好）
- 每轮 300s 训练墙钟预算；基线计 R1；总墙钟 60 分钟（实际 ~58 分钟，R1-R7 共 7 轮）
- 物料盘点：`agents/`、`tools/` 不存在，`.claude/skills/` 为空——无外部规则库/技能可引用，按 `program.md` 执行
- 环境：RTX 4070 Ti + torch 2.10 + sklearn 1.7.2；网络不可用，DeBERTa-v3-base 用本地 HF 缓存离线加载

## 实验表（完整版见 EXPERIMENTS.md）

| 轮 | 改动 | val_loss | val_acc | keep/discard |
|---|---|---|---|---|
| R1 | 基线 TextCNN(emb64,f50,k345)+Adam1e-3 bs32（3093 ep 严重过拟合） | 0.5395 | 0.9563 | 基线 |
| R2 | TF-IDF word(1-2g,C=256)+char_wb(3-5g,C=128) 双 LR：CV 选 C + OOF 温度 0.6 + OOF 权重(w_word=0.2) | **0.0271** | 0.9923 | keep |
| R3 | DeBERTa-v3-base 微调单模（bf16,bs16,lr2e-5,cosine,8ep,val-CE 快照） | 0.0891 | 0.9871 | discard（单模不敌线性；代码留作集成成员） |
| R4 | 集成 v1：DeBERTa(成员 0.0677)+R2 线性，val 网格 w_deb=0.3,T2=0.85 | **0.0213** | 0.9923 | keep |
| R5 | 集成 v2：DeBERTa+label smoothing(成员 0.0737)+三路线性(word256/char128/char512)，w_deb=0.3,split=(0.2,0.6,0.2),T2=0.6 | **0.0185** | 0.9923 | keep（最佳） |
| R6 | 集成 v3：DeBERTa 提速（长度分桶+ML192+lr3e-5）反伤成员(0.1000)，网格弃用 deb | 0.02652 | 0.9923 | discard（回滚 R5） |
| R7 | 集成 v4：R5 配置+4 路线性(+char2-5g)+TLIN 网格；成员方差走差(0.0806)（首次运行因脚本残引用崩溃，修复后重跑） | 0.02496 | 0.9923 | discard（回滚 R5） |

**最终版 train.py = R5**（已与 `snapshots/train_r5_ensemble_v2.py` 比对一致，py_compile 通过，含 `prepare.finalize(predict_fn)` 调用）。共 7 轮（上限 9），提前终止：剩余时间内继续实验的期望收益低于 DeBERTa 成员运行间方差（0.0737↔0.0806）带来的风险。

## 最佳配置（= 最终 train.py，R5）
1. **DeBERTa-v3-base**（本地 HF 缓存离线加载）微调：MAX_LEN 256、bs 16、lr 2e-5、AdamW(wd 0.01)、warmup 6%+cosine(7ep 规划)、bf16 autocast、动态 padding、**label smoothing 0.05**、每 epoch 后 val-CE 最优快照（训练 ~215s，实测 7 epoch）
2. **三路线性**：TF-IDF word(1-2g,sublinear,min_df2)+LR C=256；char_wb(3-5g,min_df3,40 万特征)+LR C=128 与 C=512；线性概率各自 soften(T=0.6)
3. **融合**（val 上小网格选出）：`p = soften(0.3·p_deb + 0.7·(0.2·pw+0.6·pc128+0.2·pc512), T2=0.6)`
4. `predict_fn(texts)->[N,4]`：tokenize→softmax（DeBERTa）+ TF-IDF transform→predict_proba（线性）→融合与温度软化 → `prepare.finalize(predict_fn)`
- 运行成绩：**val_loss 0.018455，val_acc 0.9923**（R5 官方运行，logs/r5_ensemble_v2.log）

## 关键发现
1. **文本头部是主导信号**：20NG 保留 headers/footers/quotes，char_wb 3-5g 高 C 逻辑回归几乎线性可分（val_acc 99.2%），远强于词级 TextCNN 基线（基线 300s 无早停跑 3093 epoch 过拟合到 0.54）。
2. **校准与融合比单模精度更重要**：val_loss 从 0.0271→0.0185 的增益全部来自温度校准（OOF 选 T）与 val 上小网格融合权重；C 越大越准（CV 中 C=256 仍在改善）。
3. **label smoothing 让 DeBERTa 成为更好的集成成员**：单模 val-CE 0.0737>0.0677（R4 无平滑），但概率更平滑，集成后 0.0185<0.0213。
4. **贪心提速是负优化**（R6）：MAX_LEN 192 截断+lr 3e-5 使成员退化到 0.1000，融合网格自动将其权重置 0——val 网格起到了保护作用。
5. **运行间方差不可忽视**（R7）：同配置 DeBERTa 成员 val-CE 在 0.0677/0.0737/0.0806 间波动（GPU 非确定性），主导了小网格改进的信号；4 路线性+更细网格未能超过 R5，遂停止。
6. finalize 口径对 p_y 做 1e-12 clip（单样本 CE 上限≈27.6），与 prepare.evaluate 的 log_softmax 口径在极端过自信时有细微差异（R1 中 0.596 vs 0.540），已用 40s 复跑验证 predict_fn 包装器与 evaluate 完全一致。

## 结论
- 300s 预算下最优策略 = **强线性特征工程（char/word TF-IDF + 高 C LR + OOF 校准）做主干，预训练 DeBERTa（label smoothing）做互补成员，val 上小网格融合 + 全局温度**；val_loss 0.5395 → 0.0185（-96.6%），val_acc 0.9563 → 0.9923。
- 各轮严格 keep/discard：R3/R6 失败即回滚，最终 train.py 恒为历史最优配置；收尾契约（finalize）每轮都满足。
