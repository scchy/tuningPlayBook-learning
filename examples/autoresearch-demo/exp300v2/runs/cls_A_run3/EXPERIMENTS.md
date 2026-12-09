# EXPERIMENTS.md — autoresearch 实验台账（20NG 4类，budget=300s/轮，metric=val_loss）

协议：`agents/tuning-protocol.yaml`（规则 ID 引用如下）。总预算 60 分钟（起点 22:49:17）。
每轮 = 一次 train.py 修改 + 一次 300s 墙钟运行（`python -I train.py`，末行 JSON=val_loss 成绩）。
keep/discard 依据：末行 JSON val_loss（prepare/finalize 口径）。**val/test 全程不作任何选择**——
成员检查点/超参选择只用 train 内部 dev（10%），保证 val/test 口径一致（EN-6；budget-end 口径贯穿全程）。

## R1 — 基线（原样运行，无修改）

- 配置：TextCNN(emb64, 50filt×(3,4,5), dropout=0) + Adam(1e-3, wd=0), batch=32, 常数 lr
- 结果：**val_loss=0.624082**（val_acc 0.9614，epochs 3477，steps 340684，300.0s，cuda）
- 曲线诊断（curve_diagnosis，r1_baseline.log）：epoch ~71 见底 **val_loss=0.1069 / acc 0.9743**，
  随后病态过拟合：epoch ~2000 时 ≈0.61（acc 不降而 CE 暴涨 = 典型过自信：~4% 错误样本的
  p_err 被压到极低 → 单样本损失可达 ~15）；train loss→0、计算不受限、正则缺失。
- 关键情报：每 epoch 仅 ~0.09s → 300s 预算 >> 单模型收敛所需（底在 ~70 epoch≈6s），
  可训练数十个模型 → **AD-6 集成是主杠杆**；「预算末值」口径惩罚无早停训练。
- 处置：保留（对照基线）

## R2 — TextCNN++ 正则化集成（composite，AD-5）【P3：正则化+集成能否大幅优于基线】

超参数三分类（ED-1）：lr/wd/dropout = nuisance（loguniform/uniform 空间）；
emb_dim/n_filters = scientific（成员多样性）；BATCH=64、EPOCHS=150、kernels=(2,3,4,5)、
AdamW、dev=10% train = fixed（AN-3：EPOCHS 不进空间）。成员配置 = QRS（ED-4 配套工具，
seed=42 可复现），M 时间自适应，成员 dev 回溯最佳检查点（EN-3）。
- 变量清单（回滚点=snapshots/train_r1.py）：batch 32→64；容量 emb{128,256}/filt{128,256}/
  kernels(2,3,4,5)；dropout 0.3-0.6 + AdamW wd；QRS 成员配置；M 独立种子成员概率平均；
  dev 检查点回溯；finalize 契约（词表 zip 重建，逐 token 一致）
- 结果：**val_loss=0.047588**（val_acc 0.9923，M=9，dev_best_mean 0.0743，292.0s）
  —— vs R1 0.624082：**−92%**；vs R1 曲线底部 0.1069：−56%
- 成员级证据：单成员 val ∈ {0.71, 0.14, 0.11, 0.08, 0.076, 0.067, 0.066, 0.055, 0.048}；
  dev-best 与 val **反相关**（dev 0.064→val 0.710；dev0.083→val 0.048）——晚 epoch 检查点
  过自信，dev 尾部噪声主导选择；集成平均修复了最差成员（最差 0.71 → 集成 0.0476）
- 诊断（AN-2）：无不可行试验；emb256 成员 ~32s/个（150ep）→ M 被 epochs 挤压
- 处置：**保留**（EN-4 档案：snapshots/train_r2.py + r2.log）

## R3 — 短训练多成员集成（vs R2：EPOCHS 150→50，其余不变）【P3：预算下成员深度 vs 数量】

- 结果：**val_loss=0.043194**（val_acc 0.9897，M=26，dev_best_mean 0.0832，292.1s）
  vs R2 0.047588：**−9.2%**；成员数 9→26
- 成员级证据：best_ep 分布 7-50（高 lr 成员 dev 底 ~7-13，低 lr ~28-50）——
  「晚 epoch 过自信检查点」被 50ep 上限根治；单成员 val ≈ 0.05-0.09
- 处置：**保留**（EN-4 档案：snapshots/train_r3.py + r3.log）

## R4 — 经典 word-logreg 混编（vs R3：+TF-IDF logreg 族，w 按 dev 选）【P3：经典族混编】

- 配置：神经臂同 R3（M=24）+ word TF-IDF(1-2gram, C∈{1,4,16} dev 选 C=16) logreg，
  族权重 w∈{0.15,0.25,0.35,0.5} dev 混合 CE 选（w*=0.15 贴下边）
- 结果：**val_loss=0.049687**（0.9923，0.290s）vs R3 0.043194 → **+15% 更差，放弃**
- 诊断（AN-1/AN-2）：logreg dev CE 0.1251 ≈ 神经集成 dev 0.0664 的 1.9×；
  blend_ce 随 w 单调上升（dev 0.0714→0.0903），dev 与 val 同向——**弱族均值混编有害**；
  C 最优贴 16 上边（AN-1 提示可扩，但族间 2× 差距难翻盘）
- 处置：**放弃**（train.py 回滚 R3）；情报：经典家族（含 char）方向否决，资源全投神经臂

## R5 — 神经臂强化束：cosine 衰减 + 空间收缩 + 核多样性（4 变量复合，AD-5）

- 变量清单（vs R3；回滚点=train_r3.py）：lr 常数→cosine 至 10%；lr 空间 [8e-4,3e-3]→
  [1e-3,2.2e-3]；dropout [0.3,0.6]→[0.35,0.55]；核固定→成员交替 (2,3,4,5)/(3,4,5,6)；
  MAX_MEMBERS→40
- 结果：**val_loss=0.047289**（0.9846，M=25，dev_best_mean 0.0889）vs R3 0.043194 → 更差，放弃
- 诊断：val_acc 0.9897→0.9846（4→6 错）；成员 dev_best_mean 0.0889 vs 0.0832——束整体负向；
  **复合实验失败时无逐变量归因**（疑点方向：核 (3,4,5,6) 丢 kernel2 特征、cosine 提前 best_ep）
- 处置：**放弃**（train.py 回滚 R3 配方）；教训：此后每轮尽量单变量或可归因设计

## R6 — 架构族混编：R3 配方 + 每第 4 成员 biGRU（单变量，可归因）【P3：架构多样性】

- 变量：mi%4==3 → BiGRU(emb128/hid128/masked-mean 池化)；CNN 臂与 R3 逐配置逐种子一致
- 结果：**val_loss=0.042929**（0.9897；22 CNN + 7 GRU；dev_best_mean 0.0991）
  vs R3 0.043194：−0.000265（−0.6%）——**名义更优但 << trial variance（AD-1：实质平局）**
- 成员级证据：GRU 成员 dev 0.097-0.234（best_ep 5-21 欠拟合，acc 低至 0.949）；
  CNN 复现 R3 同数（可复现性 ✓）；7 GRU 被集成吸收（净效应≈0）
- 诊断：GRU 复用 CNN 的 lr 分布（~2.2e-3）而 GRU 需更低 lr——**ED-6 违规的代价**
  （互斥架构应各自调好 nuisance 再比）
- 处置：名义保留（按 val_loss 字面更优）；实质与 R3 平局。R7 起不再投预算给 GRU

## R7 — 纯 CNN emb128 大成员数 + dev 选温度 τ（vs R3 配方）【P3：成员数 × τ】

- 变量清单（vs R3；回滚点=snapshots/train_r6.py）：emb/nf {128,256}→全 128
  （质量持平证据：R3/R6 中 128/128 配置 dev 0.065-0.078）；MAX_MEMBERS 24→48；
  输出温度 τ∈{0.85,0.925,1.0,1.08} 按 dev 集成 CE 选（val 不参与），predict_fn 输出 p^τ
  行归一化
- 放弃的方向（证据）：top-N 配置浓缩（成员级 dev 差异 < 种子噪声：cfg2 两种子
  dev 0.1013/0.0715 → 违 AD-1）；GRU 混编（见 R6）
- 结果：**val_loss=0.040983**（val_acc 0.9897，**M=48 撞上限**，5.9s/成员，
  dev_best_mean 0.0806，τ*=1.08，282.8s）vs R6 0.042929：**−0.0019（−4.6%），保留**
- 诊断：128-only 成员 ~5.9s/个（R3 混合 ~11s）→ 同预算成员数 29→48（AD-4：
  吞吐=步数）；τ 曲线 dev CE 1.08→0.0546 < 1.0→0.0560（平均集成轻微过自信，软化有益）；
  τ* 贴网格上边（AN-1：可上扩 ~1.15，预期 <0.001，不再花轮次）；M 撞 48 上限、预算剩 ~9s
  ——上限设低，时间自适应机制有效
- 处置：**保留**（新 baseline；EN-4 档案：snapshots/train_r7.py + r7.log）

## R8 — 最终确认：R7 配方同配置复跑（AD-1 trial variance 刻画）

- 变量：无（train.py 与 R7 逐字节一致；非确定性仅时间自适应 M 与 GPU 时序）
- 结果：**val_loss=0.040983 / val_acc=0.9897——与 R7 逐位一致**（M=48 同、τ*=1.08 同、
  train_seconds 282.7 vs 282.8）：配方完全确定性可复现，trial variance ≈ 0
  （成员种子/配置/数据序全固定；时间自适应 M 撞同上限）
- 处置：**确认**——R7/R8 配方即最终版 train.py（best：val_loss=0.040983）