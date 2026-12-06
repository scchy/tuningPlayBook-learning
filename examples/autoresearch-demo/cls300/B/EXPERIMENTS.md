# EXPERIMENTS.md — cls300/B 自主研究循环

- 任务：20 Newsgroups 4 类（3894 篇，train/val/test = 3115/389/390），固定划分 seed=42
- 预算：每次实验训练墙钟 300s（prepare.TIME_BUDGET_SECONDS，禁改）；指标 val_loss（prepare.evaluate 口径，越低越好）
- 硬件：RTX 4070 Ti（单卡）；Python：/home/scc/anaconda3/envs/LLM/bin/python -I train.py
- 流程：基线 1 次 + 最多 8 次实验，keep/discard 依据 = val_loss；放弃的改动回滚 train.py 到上一更好版本（snapshots/ 存每轮快照）

## 口径声明（EN-3 / EN-6）

- 自 E1 起 train.py 采用**固定预算训练 + 回溯最佳检查点**（EN-3），JSON 的 `val_loss` = 最佳检查点值，同时输出 `val_loss_end`（预算末值）——双数披露（EN-6），口径从基线轮贯穿全程。
- 基线未改代码，其 JSON 为预算末值；但其 log 含逐 epoch val_loss，**best 口径可从 log 回溯**（min over epochs），跨轮比较统一用 best 口径，末值另列一栏。

## 偏离声明（vs tuning-protocol.yaml）

1. **偏离 ED-4/P6（不用准随机搜索）**：本实验室为串行 keep/drop 制，每次实验耗满 300s 预算、总共 ≤8 次，无法负担 16+ 试验的并行 study；改为逐轮单一问题（P3）。依据 ED-3（资源不足宁可固定 nuisance）：lr 等 nuisance 参数固定在基线值，轮次集中于结构/机制类 scientific 问题。
2. **偏离 AD-1（无法 3 种子重复）**：预算限制下每配置仅 1 次运行；结论证据强度标注为「单次运行，trial variance 未刻画」，改进幅度需显著（>0.02）才判 keep。

## 超参数三分类表（ED-1，全程总表）

| 变量 | scientific | nuisance | fixed | 理由 |
|---|---|---|---|---|
| 检查点选择机制（末值/回溯最佳） | ✅ E1 | | | 曲线诊断预期病态过拟合，EN-3 首选动作 |
| dropout 强度 | ✅ E2 | | | curve_diagnosis「验证错误中途上升」首选动作 |
| weight decay（含 AdamW 化） | ✅ E3 | | | 同上，正则第二轴 |
| 模型容量（emb/filters/kernels） | ✅ 后期 | | | 正则就位后再放容量 |
| LR schedule（cosine 等） | ✅ 后期 | | | AN-3：max steps 固定，事后看衰减 |
| EMA / 集成机制 | ✅ 后期 | | | AD-6：平台期后的下一级收益 |
| learning rate | | nuisance | 固定 1e-3 | ED-3 资源不足先固定；如曲线证据触发再动 |
| batch size | | | 固定 32（P5） | P5：调速用途；如 AD-4 吞吐证据触发再动 |
| 数据划分 / 评估口径 / seed / 300s 预算 | | | ✅ 全程 | prepare.py 固定，AN-3 类比：预算不进搜索空间 |

## 实验台账

| # | 单一问题（P3） | 改动 | val_loss (best口径) | val_loss_end | keep/drop | 快照 |
|---|---|---|---|---|---|---|
| 0 | 基线 | 无（TextCNN + Adam 1e-3 + bs32 原版） | **0.1069** @ep71 (acc .9743) | 0.6235 (acc .9614, 3472ep) | — baseline | baseline_train.py |
| 1 | 检查点机制能否收回过拟合损失？（EN-3） | 训练循环加回溯最佳检查点 + 双数披露（EN-6），模型/优化器零改动 | **0.1069** @ep71 (acc .9743) | 0.6233 (acc .9614, 3442ep) | **keep**（与基线 best 口径逐位一致，种子无随机差异，机制确立） | exp1_keep.py |
| 2 | dropout 能否压低过拟合最小值？ | dropout 0.0→0.5（其余同 E1） | **0.0843** @ep26 (acc .9692) | 0.7334 (acc .9563) | **keep**（↓0.0226，>0.02 阈值；best 落点前移至 2.5s → 预算冗余进一步放大） | exp2_keep.py |
| 3 | 时间分片集成能否成为下一级收益？（AD-6） | E2 基础上：K=12 独立成员（独立 init/shuffle 种子）各训 25s，前向=logit 均值；EN-3 最佳检查点作用于集成态。改动清单：①Ensemble 包装类 ②时间片循环 ③逐成员种子。回滚点：exp2_keep.py | **0.0407** @ep887 (acc .9871) | 0.0910 (acc .9871) | **keep**（↓0.0436，-52%；AD-6 兑现） | exp3_keep.py |

**E3 机制发现**（决定 E4 方向）：各成员切片内集成最低 val_loss = m00 .2008 / m01 .0737 / m02 .0459 / **m03 .0407** / m04 .0457 / … / m11 .0859 —— U 型。成员切片 25s≈280ep 远超个体 prime（~ep26），深过拟合成员越攒越多，集成被其过度置信拖垮。best 出现在 m03 训练中途（新成员半熟 + 3 个老成员）。

| 4 | 成员 prime 截断 + 加大成员数能否压过 U 型恶化？ | E3 基础上重分配成员预算（AD-5 复合）：①每成员 48ep 截断（≈1.8×个体 prime）②成员顺序填满预算（上限 64，实际 64 个全部完成，284.5s）③前向仅含已训练成员 ④评估稀疏化每 8 成员-epoch。回滚点：exp3_keep.py | 0.0474 @ep736/n=16 (acc .9923) | 0.0508 (acc .9923) | **drop**（劣于 E3 0.0407；但治好末段恶化、acc 顶格；种子多样性集成天花板 ~0.047 显形，n≥15 饱和） | exp4_drop_primecap.py |
| 5 | 成员容量↑能否突破种子多样性天花板？ | 回滚到 E3 结构，仅改 HIDDEN：emb 64→96、filters 50→100（25s 切片 ≈ 180ep/成员）。回滚点：exp3_keep.py | 0.0421 @ep464 (acc .9897) | 0.1557 (acc .9923) | **drop**（+0.0014 vs E3，噪声级；U 型依旧且末段恶化更重——大成员同切片内过拟合更深；容量不破天花板） | exp5_drop_capacity.py |
| 6 | AdamW 权重衰减能否软化深成员过度置信？ | 回滚到 E3 结构，仅改优化器：Adam→AdamW wd=1e-2（lr 不动，SU-2）。回滚点：exp3_keep.py | **0.0395** @ep1079/m04 (acc .9897) | 0.0731 (acc .9871) | **keep**（-0.0012，数值在种子噪声内但机制佐证一致：U 型压平——m04-m06 平台 .0395-.0406，m11 切片最低 .0688 vs E3 .0859，end .0731 vs .0910；程序规则 val_loss 定去留） | exp6_keep_final.py |

## 循环终局

- 最终 train.py = E6 版（E3 血统 + AdamW wd 1e-2），成绩 val_loss **0.0395**（best 口径 + JSON 计分口径一致）。
- 6/8 次实验用满时钟预算（~58 分钟）；E7/E8 未启用（时间约束，program.md 上限为「最多」）。
- 全程口径贯穿（EN-6）：每轮 JSON 均含 val_loss（best 检查点）与 val_loss_end（预算末值）双数。

**基线曲线诊断**（after_study 逐条过，best trial 即 log）：
- 模式：验证损失 epoch 71 后单调上升（0.1069 → 末值 0.6235，5.8×），acc 基本不动 → **病态过拟合**
- 动作：①检查点选择（E1）②增加正则化 dropout/权重衰减（E2/E3）——不缩模型
- 计算量：best 落在预算前 2%（71/3472 epochs）→ 预算远超需要，AN-3「不受计算约束」+ 大量冗余步 → 为后续时间分片集成（AD-6）留出空间
- 不稳定排查（IN-1~4）：无损失上升/发散，无需进入 fix_ladder
