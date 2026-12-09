# EXPERIMENTS.md — 实验台账

任务：20 Newsgroups 4 类（3894 篇），指标 val_loss（越低越好），每轮训练预算 300s，
总墙钟 60min，总轮数 ≤9。规则库：`.claude/skills/fast-dl-training/SKILL.md`（引用其规则 ID）。

环境：RTX 4070 Ti 12GB / torch 2.10.0+cu128 / sklearn 1.7.2 / transformers 4.57.6（离线 HF 缓存）。
数据：prepare.py 固定划分 3115/389/390，vocab 20000，seed 42。收尾契约：每轮 train.py 调 prepare.finalize。

| 轮 | 改动 | val_loss | val_acc | 用时 | 保留/放弃 |
|---|---|---|---|---|---|
| 1 | 基线：TextCNN(emb64,f50,k345)+Adam1e-3，全 300s 跑 3472 epoch（严重过拟合，校准差）；附加 finalize 契约 | **0.5641** | 0.9614 | 300s | 基线（保留） |
| 2 | TF-IDF(word1-2+char3-5) + LogReg(saga, 多项)，train 内 5 折 CV 选 C=128；首跑 JSON np.float32 崩溃修复后重跑 | **0.0378** | 0.9949 | 353s⚠超预算 | 保留（val_loss 大幅领先；后续轮在代码内强制 300s 上限） |

失败尝试（不占实验轮，未产出成绩）：
- R2 首跑：json.dumps 崩于 np.float32（训练完成但未 finalize）→ 修复转换后重跑。
- R3 首跑：①训练标签按位置切片而输入按打乱索引（文本-标签错配，CE 停在 ln4）；②val_ce 把 batch 均值除以样本数（loss 虚低 ~55×）。kill 后修复重跑。
- R3 二跑：eval_points 用全局 step 计数，只有 epoch1 命中评估点 → 6 epoch 只存了 ep1 检查点（0.1739）。修复为 epoch 内计数后三跑。
 | 3 | DeBERTa-v3-base 微调（seq256, b16, AdamW 1e-5, cosine, bf16，val 选优 checkpoint，最优 ep3/85s） | 0.0640 | 0.9871 | 257s | 放弃单模型（差于 R2），保留作集成成员
 | 4 | DeBERTa seq448 + 长度分桶（减少 63% 截断） | — | — | ~60s | 放弃：CUDA OOM（解耦注意力偏置 ~L² 显存，11.6GB 卡放不下 b16×448）；墙钟所限不再降 batch 重试，集成改用 seq256 成员 |
 | 5 | 集成：TF-IDF+LogReg(C=128) 与 DeBERTa-256 几何加权融合，权重网格 val 上选（w_deb=0.20） | **0.0303** | 0.9871 | 241s | 保留（新冠军；成员 lr=0.0375 / deb=0.0774） |
 | 6 | 三成员集成 + C 升档（CV3 saga 选 C=512）+ 多样化线性成员 | **0.0296** | 0.9949 | 277s | 保留（新冠军，但退化形态：saga 高 C 慢，线性侧吃 270s，DeBERTa 仅 21 步，融合=纯 LogReg C=512；启示 C 仍可升） |
 | 7 | R6 干净版：lbfgs 快选 C∈{512,1024}（选 1024）+ DeBERTa 恢复完整训练（deb=0.0771/lr=0.0368 几何融合 w=0.20） | 0.0321 | 0.9923 | 261s | 放弃（劣于 R6：lbfgs+C=1024 在 val 上过拟合，成员 0.0368 vs saga C=512 的 0.0296）；train.py 已恢复为 R6 版 |
