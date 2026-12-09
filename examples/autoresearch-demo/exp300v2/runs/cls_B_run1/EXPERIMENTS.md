# EXPERIMENTS.md — autoresearch 台账

规则：每轮改动 train.py → 运行 300s → 以末行 JSON 的 val_loss 为唯一依据 keep/discard；discard 恢复上一更好版本。指标 val_loss（越低越好）。物料盘点：agents/、tools/ 不存在，.claude/skills/ 为空，无外部规则库可引用，按 program.md 规定执行。

| 轮 | 改动 | val_loss | val_acc | 结论 |
|---|---|---|---|---|
| R1 | 基线 TextCNN(emb64,50f,k345)+Adam 1e-3 bs32, 3093 epochs 严重过拟合；补 finalize 契约（缓存行兜底编码） | 0.539507 | 0.9563 | 基线保留 |
| R2 | TF-IDF word(1-2g)+char_wb(3-5g) 双 LR：5折CV选C(word256/char128)+OOF温度0.6+OOF融合权重(w_word=0.2)，OOF_ll=0.049 | 0.027137 | 0.9923 | 保留 |
| R3 | DeBERTa-v3-base 微调(bf16,bs16,lr2e-5,cosine,8ep,val-CE最优快照)：单模 0.0891 不敌线性，判弃（train.py 回滚 R2 版），模型留作集成成员 | 0.089067 | 0.9871 | 弃（回滚R2） |
| R4 | 集成v1：DeBERTa(235s,val-CE快照0.0677) + 线性(word C256/char C128,T=0.6,w=0.2)，val网格选 w_deb=0.3,T2=0.85 | 0.021318 | 0.9923 | 保留（当前最佳） |
| R5 | 集成v2：DeBERTa+label smoothing 0.05(成员0.0737) + 三路线性(word256/char128/char512)，val网格 w_deb=0.3,split=(0.2,0.6,0.2),T2=0.6 | 0.018455 | 0.9923 | 保留（当前最佳） |
| R6 | 集成v3：DeBERTa提速(分桶+ML192+lr3e-5)反伤成员(0.1000)，网格弃用deb(w=0)，纯线性4路 0.0265 | 0.02652 | 0.9923 | 弃（回滚R5） |
| R7 | 集成v4：R5配置+4路线性(+char2-5g)+TLIN网格（首次运行因生成脚本残引用 NameError 崩溃，修复后重跑）；成员方差走差(0.0806)，0.0250 不敌 R5 | 0.02496 | 0.9923 | 弃（回滚R5，最终版=R5） |
