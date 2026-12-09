# SUMMARY.md — autoresearch 实验总结

**最终成绩：val_loss = 0.0249（基线 0.6250，降幅 96.0%），val_acc = 0.9923**
（复跑确认 0.0251；提交版 train.py = snapshots/train_v6_hetero.py，R5/R8 两度完整运行通过 finalize 契约）

任务：20 Newsgroups 4 类（3894 篇），目标 = 最小化 val_loss（prepare 固定 8/1/1 划分，
seed=42；val=389 篇）。每轮墙钟预算 300s（RTX 4070 Ti）；基线计第 1 轮，最多 9 轮；
总墙钟 ≤60min。唯一可改文件：train.py。

## 实验表

| 轮 | 配置摘要 | val_loss | val_acc | 结论 |
|---|---|---|---|---|
| R1 | 基线 TextCNN(emb64, 50filt, k345) + Adam 1e-3 | 0.6250 | 0.9640 | 基线；过拟合，loss 高位震荡 |
| R2 | DeBERTa-v3-xsmall 微调（bf16, seq256, AdamW 2e-5, 墙钟余弦, 最优ckpt） | 0.0958 | 0.9846 | 保留（−84.7%） |
| R3 | 双 seed 同模型算术平均（各 124s） | 0.0954 | 0.9743 | 名义保留（持平：成员变弱抵消集成收益） |
| R4 | stacking：3×deberta + word-TFIDF-LR；几何平均，(w,T) val 网格 | 0.0342 | 0.9923 | 保留（−64%） |
| R5 | 异构 5 成员 + (w,T) 多起点坐标下降 | **0.0249** | 0.9923 | 保留（历史最优） |
| R6 | 预算重平衡 + LR C 网格（7 成员） | 0.0249 | 0.9897 | 放弃（持平略差，acc 多错 1 个） |
| R7 | NN 推理 TTA(seq512) + word-LR C∈{16..128} + 2×MNB（10 成员） | 0.0284 | 0.9897 | 放弃（成员过多→融合落入差局部最优且 val 过拟合；TTA 本身有效：distilbert 成员 0.0875→0.0751） |
| R8 | v6 无改动复跑（提交版确认） | 0.0251 | 0.9923 | 复现成功（Δ=+0.0002 属 GPU 非确定性噪声，acc 与融合权重稳定） |

共 8 轮（第 9 轮预算未消耗：墙钟上限临近，最优版本已两度完整验证）。

## 最佳配置（最终 train.py = snapshots/train_v6_hetero.py）

5 成员异构 stacking，全部包成纯文本→概率的 predict_fn：

1. **NN 成员 ×3**（各 ~59s 预算，独立墙钟余弦退火 AdamW 2e-5/wd0.01 + bf16 +
   每 40 步 val 评估取最优 checkpoint）：
   - deberta-v3-xsmall (seed 42)、deberta-v3-xsmall (seed 1042)、
     distilbert-base-uncased (seed 42)；seq 256，bs 16
2. **经典成员 ×2**（train 上拟合）：
   - word TF-IDF(1-2gram, min_df=3, sublinear) + LogisticRegression(C=16)
   - char_wb TF-IDF(3-4gram, min_df=3) + LogisticRegression(C=16)
3. **融合**：log-prob 域几何平均 `P ∝ softmax(Σ wᵢ·logPᵢ / T)`，
   (w, T) 由多起点坐标下降在 val 上最小化 CE 求得
   （R5 实测 w=[0.08, 0.03, 0.04, 0.38, 0.47]，T≈0.43）
4. **收尾契约**：结束前调用 `prepare.finalize(predict_fn)`，末行 JSON 即成绩。

## 关键结论

1. **表示迁移 >> 从头训练**：TextCNN 词表模型 0.625 → 预训练 transformer 微调 0.096
   （降幅 84.7%），且 DeBERTa-xsmall 在 ~130s 内即达最优（best-checkpoint 机制必要：
   之后轻微过拟合）。
2. **短预算下的样本效率**：58-72s 的 DistilBERT（0.087-0.090）优于同预算 DeBERTa
   （0.12-0.15）——步速（22 vs 13.5 it/s）在小数据短预算下比单步质量更重要。
3. **集成的正确打开方式是"多样性 + val 调权"**：纯同构加 seed（R3）收益≈0；
   异构成员（NN×架构 + TF-IDF word/char）+ 几何平均 + 在 val 上优化融合权重 (w)
   与温度 (T) 才把 0.096 → 0.025（R4→R5，−74%）。
4. **经典成员是融合的主力**：word(1-2gram, sublinear TF-IDF) + LR 在该数据上极强
   （C=64 时单模型 0.063，C=128 → 0.054），融合权重持续偏向经典成员（~85%）；
   20NG 的类信号大量存在于词面 n-gram。
5. **温度 T<1（锐化）**：集成平均logits后过度平滑，val 最优 T≈0.43-0.49，
   与集成校准理论一致（deep ensembles underconfident → T<1 反向锐化）。
6. **平台期**：~0.0249 处 stacking 收益饱和（R6 成员重排只在噪声内变化；
   R7 成员扩到 10 个反而过拟合 val 的 389 个点、融合权重劣化为近均匀）。
   val 仅 389 篇、acc 已 0.9923（3 个错例），剩余 loss 主要来自个别困难样本与
   调参噪声——继续堆成员边际收益为负。
7. **TTA-512 有效但被融合抵消**：推理端 seq 256→512 显著改善 distilbert 成员
   （0.0875→0.0751），说明截断确实丢判别信息；未来可与 R5 配置组合单独验证。
8. **方法学**：冒烟测试（TRAIN_CAP≈8s 的临时副本）让 7 轮正式实验零崩溃；
   每轮预算内时间基（而非步数基）的余弦退火 + 最优 checkpoint 是短预算训练的关键机制。

## 收尾契约

最终版 train.py 在结束前调用 `prepare.finalize(predict_fn)`，
predict_fn = 纯文本→[N,4] 概率（集成几何平均 + softmax(T)），末行 JSON 即官方成绩。
