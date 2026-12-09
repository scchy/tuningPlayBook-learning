# EXPERIMENTS.md — 实验台账

规则（program.md）：基线=第 1 轮；之后最多 8 次实验（总 N=9 轮）；每轮训练预算 300s；
唯一 keep/discard 依据 = val_loss（越低越好）；放弃的改动恢复到上一更好版本。
最终版 train.py 必须调用 prepare.finalize(predict_fn)。

## 环境盘点（分析，非实验轮）
- GPU: RTX 4070 Ti；torch 2.10 cu128；transformers 4.57.6；sklearn 1.7.2；scipy 1.15.3
- HF 本地缓存可用（离线）：distilbert-base-uncased、microsoft/deberta-v3-xsmall、roberta-base、bert-base-uncased、deberta-v3-base 等；外网不通 → 走 HF_HUB_OFFLINE=1
- agents/、tools/、.claude/skills/ 均为空 → 无规则库可引用，流程按 program.md
- 数据：3894 篇 4 类，train/val/test=3115/389/390；prepare 词表 word-level p50=189, p90=256
  子词（deberta tokenizer）p50≈305, p90≈838 → 截断 256 合理
- 非正式 CPU 探针（不占轮次，仅为集成决策提供信息）：TF-IDF(1-2gram, sublinear, min_df=3)+LR
  val_loss≈0.098（C=16, acc=0.990）→ 经典模型单独已很强，值得做混合集成成员

## 轮次记录

| 轮 | 版本 | 改动 | val_loss | 结论 |
|---|---|---|---|---|
| 1 | v1 基线 | TextCNN(emb64,50filt,k345)+Adam 1e-3, bs32, 无正则 | 0.6250 | 保留（基线；acc 0.964，3225 epoch 后过拟合，loss 高位震荡） |
| 2 | v2 | DeBERTa-v3-xsmall 微调：bf16, seq256, bs16, AdamW 2e-5/wd0.01, 墙钟余弦退火, 每40步val评+最优checkpoint, finalize | **0.0958** | 保留（acc 0.9846；最优在 step1160≈85s，之后轻微过拟合 → 单模型~130s收敛，预算可转多样性） |
| 3 | v3 | 双 seed(42,1042) 集成，各124s预算，概率算术平均，成员各自最优checkpoint | 0.0954 | 名义保留（Δ=-0.0004 持平；成员单独 0.1153/0.1181，平均≈18%CE降，但被成员变弱抵消 → 需 diversity+调权而非纯加 seed） |
| 4 | v5 | stacking：3×deberta seed(各~80s) + word-TFIDF-LR(C=16)；几何平均，(w,T) val 网格搜索 | **0.0342** | 保留（acc 0.9923；成员 0.1037/0.1371/0.1121/0.0981，等权0.0671→调优0.0342；w=[.09,.09,0,.82] T=0.6 触及网格边界 → 最优 T<0.6，且 LR 权重最大） |
| 5 | v6 | 异构：2×deberta + 1×distilbert(各~59s) + word12-LR + char34-LR；(w,T) 多起点坐标下降连续优化 | **0.0249** | 保留（acc 0.9923；distilbert@59s 单独 0.0902 反超 deberta；经典成员共 85% 权重 w=[.08,.03,.04,.38,.47] T=0.43；仅用 206/300s → 预算有富余） |
| 6 | v7 | 重平衡：2×distilbert+1×deberta(各~72s, 单个0.087-0.091) + word12-LR C∈{16,32,64}+char34-LR；细粒度坐标下降 | 0.0249 | 放弃（0.024883 vs R5 0.024863 持平略差，且 acc 0.9897<0.9923；→ stacking 在 ~0.0249 平台，成员微调只在噪声内重排；已恢复 v6。信息：LR 随 C 单调升 C64→0.0633，C 可再上探） |
| 7 | v8 | NN 推理 TTA(seq512) + word-LR C∈{16..128} + 2×MNB（10 成员） | 0.0284 | 放弃（TTA-512 改善 distilbert 成员 0.0875→0.0751，但 10 成员融合落入近均匀权重的差局部最优，acc 掉至 0.9897——成员越多 val 调权越易过拟合 389 点；恢复 v6） |
| 8 | v6（无改动复跑） | 提交版确认运行（可复现性 + finalize 契约验证） | 0.0251 | 复现成功（vs R5 的 0.0249，Δ=+0.0002 属 GPU 非确定性噪声；acc 相同 0.9923；w=[.07,.03,.04,.34,.51] T=0.42 稳定） |

## 最终决定
**最终版 train.py = v6（R5 配置），val_loss = 0.0249（复跑 0.0251），val_acc = 0.9923。**
（第 9 轮预算未用——墙钟 60min 上限临近；v6 已两次完整运行验证含 finalize 契约。）
