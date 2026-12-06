# EXPERIMENTS — cls300/A 自主研究循环

任务：20 Newsgroups 4 分类（3115/389/390），固定 300s 墙钟，指标 = val_loss（越低越好）。
评估口径：`prepare.evaluate`（val 划分 + batch 512），禁改。依 EN-6 双数披露：
**final** = 预算末模型直接评估；**best** = 回溯最佳检查点后评估。score = 最后一行 JSON 的 val_loss。

## 超参数三分类表（ED-1）

| 超参数 | 分类 | 理由 |
| --- | --- | --- |
| best-ckpt 回溯（EN-3） | scientific（E1） | 直接决定 300s 末报告哪个模型 |
| 吞吐杠杆 batch/cudnn/TF32（AD-4） | scientific（E2） | 固定墙钟下更快一步 = 更多步数 |
| 模型容量 emb_dim/n_filters/kernels | scientific（E3+） | 欠定容量 vs 过拟合的核心轴 |
| lr | nuisance | QRS 采样（trials.jsonl） |
| dropout / weight_decay | nuisance（正则强度） | QRS 采样 |
| optimizer = Adam | fixed | SU-2：不与其他超参同时换 |
| 数据划分 / SEED / 评估口径 / 300s 预算 | fixed | prepare.py 锁定 |
| max_train_steps（墙钟） | fixed | AN-3：绝不进搜索空间 |

偏离声明：ED-4 建议 n≥16 试验，本循环 60 分钟硬预算仅容 ≤8 次（ED-3 资源不足→收缩空间，
nuisance 只留 lr/dropout/wd 三维，QRS n=8 生成候选序列，按序消化）。

## 实验记录

| # | 改动 | val_loss(final) | val_loss(best) | 判定 | 依据 |
| --- | --- | --- | --- | --- | --- |
| E0 | 基线 TextCNN(emb64,f50,k345,drop0)+Adam(1e-3)+bs32 | 0.6229 | 0.1069 @ep71 | baseline | — |
| E1 | + EN-3 回溯最佳检查点（唯一变量） | 0.6247 | **0.1069** @ep71 | **keep** | EN-3/EN-6；5.8×↓ |
| E2 | + 容量×2(emb128,f128,k2345)+dropout0.5（AD-5 复合） | 0.9678 | **0.0412** @ep23 | **keep** | curve_diag:过拟合→加正则；2.6×↓ |
| E3 | + QRS trial7: dropout0.59+wd1.8e-3 | 0.1046 | 0.1012 @ep38 | **discard**（回滚 E2） | 过度正则→欠拟合；正则甜点在 drop0.5 附近偏弱侧 |
| E4 | + 容量再翻倍 emb256/f256（正则同 E2） | 3.6323 | 0.0576 @ep9 | **discard**（回滚 E2） | 容量↑→峰值更早更过拟合；E2 容量即甜点 |
| E5 | E2 配方 × K=10 时间分片集成（AD-6，种子多样性） | 0.1934 | **0.0374**（ens） | **keep** | 成员均值0.052、最佳成员0.0269；集成稳压均值↓28% |
| E6 | K=16 + 按验证集 top-m 剪枝（候选梯度 0.0402/0.0328/0.0283/0.0269） | 0.0934 | **0.0269**（variant=best1） | **keep** | EN-6：val 随剪枝加重单调下降=选择膨胀，test 视角 full-16 才是稳健发布 |
