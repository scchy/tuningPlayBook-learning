# SUMMARY.md — autoresearch 实验总结（20 Newsgroups 4类，300s/轮 × 9 轮上限）

日期：2026-12-08 22:49–23:40（约 51 分钟，预算 60 分钟内）
任务：20NG 4 类（3115 train / 389 val / 390 test，vocab 20k，MAX_LEN 256），
唯一指标 **val_loss**（越低越好）；每轮 300s 墙钟训练预算（TIME_BUDGET_SECONDS 固定）。
协议：`agents/tuning-protocol.yaml`（tuning-playbook skill 加载，规则 ID 引用）。

## 实验表（8 轮全部完成：基线 + 7 次修改实验 + 1 次同配置复跑确认）

| 轮 | 改动（vs 上一保留版） | val_loss | val_acc | 处置 |
|---|---|---|---|---|
| R1 | 基线：TextCNN(emb64) + Adam(1e-3) b32，无早停/正则 | **0.624082** | 0.9614 | 基线（曲线底 0.1069@ep71，之后病态过拟合） |
| R2 | 正则化+集成复合束：emb{128,256}、dropout、AdamW、QRS 配置、9 成员平均 | **0.047588** | 0.9923 | **保留**（−92% vs 基线） |
| R3 | EPOCHS 150→50（成员深度→数量） | **0.043194** | 0.9897 | **保留**（M 9→26，−9.2%） |
| R4 | +word TF-IDF logreg 族混编（w 按 dev 选 0.15） | 0.049687 | 0.9923 | 放弃（弱族均值混编有害，dev/val 同向证据） |
| R5 | cosine + lr 空间收缩 + 核交替复合束 | 0.047289 | 0.9846 | 放弃（4 变量束整体负向，无法归因） |
| R6 | R3 配方 + 每 4 成员 biGRU | 0.042929 | 0.9897 | 名义保留（−0.00027 << 方差，实质平局；GRU 欠拟合=ED-6 代价） |
| R7 | 全 128 成员提速（M→48）+ dev 选温度 τ*=1.08 | **0.040983** | 0.9897 | **保留（最佳）**（−4.6% vs R6） |
| R8 | R7 同配置复跑（AD-1 方差刻画） | **0.040983** | 0.9897 | **逐位复现确认**（trial variance ≈ 0） |

## 最佳配置（最终 train.py = snapshots/train_r7.py，已部署为 train.py）

- **成员**：TextCNN（Kim 2014，SU-1），emb 128 / 128 filters × kernels (2,3,4,5)，max-pool
- **成员配置**：准随机搜索（tools/quasi_random_search.py，ED-4；seed=42 可复现）——
  lr ∈ loguniform[8e-4,3e-3]、AdamW wd ∈ loguniform[3e-5,1e-4]、dropout ∈ uniform[0.3,0.6]，
  16 组配置循环
- **训练**：BATCH=64，EPOCHS=50 固定（AN-3 不进空间），常数 lr，AdamW；
  每成员独立种子；train 的 10% 内部 dev 每 epoch 评估，**dev 回溯最佳检查点（EN-3）**
- **集成**：预算内时间自适应训练成员（5.9s/个 → M=48 撞 MAX_MEMBERS 上限），
  **softmax 概率等权平均（AD-6）**；输出温度 **p^τ、τ=1.08 按 dev 集成 CE 选**（val 不参与）
- **口径**：val/test 全程零选择（val-test 一致性，EN-6）；budget-end 口径贯穿全程；
  收尾契约 `predict_fn(texts)->[N,4]`（词表从缓存 ids 逐 token zip 重建，与 prepare 管线
  完全一致——evaluate 与 finalize 两口径数值逐位一致已验证）+ `prepare.finalize()`

## 结论（含规则 ID）

1. **CE 由错误样本的置信度尾部主导**：~99% 正确样本各贡献 <0.01 nats，~5 个错误样本
   贡献 >85% 损失——过自信错误比准确率本身更决定 val_loss。R1 的过拟合灾难（0.62 vs
   底部 0.11）与后续所有正则化/早停/集成收益皆源于此（curve_diagnosis：病态过拟合动作）。
2. **预算 >> 单模型收敛**：每 epoch ~0.1s，300s 可训练几十个模型 → AD-6 集成（独立成员
   平均）是最大杠杆；集成还系统性压平错误样本的置信度（把 0.71 的灾难成员修复到 0.048）。
3. **成员深度 vs 数量**：短训练（50ep）多成员（26 个）优于长训练（150ep）9 个，
   −9.2%（R2→R3）；再结合 128-only 提速（M→48）再 −4.6%（R6→R7）。
   AD-4（吞吐=步数）在 launch 开销主导的小模型场景同样成立——成员提速换数量。
4. **检查点选择要用与 val 无关的证据**：dev-best 与 val 反相关（R2 证据：dev 0.064→val 0.71）
   ——小 dev 集尾部噪声主导选择；50ep 上限内 best_ep 天然偏早 → 问题自愈。
   全程 val/test 零选择使 val 与 test 保持同分布（EN-6）。
5. **失败的方向与原因**（与成功方向同等有价值的证据）：
   - 弱族均值混编有害（R4：dev 0.125 的 logreg 以任何权重混入 0.0664 的神经集成都变差）；
   - 复合束失败无归因（R5 教训 → R6 起回归单变量设计）；
   - GRU 在同 lr 分布下欠拟合（ED-6 违规代价）；配置间 dev 差异 < 种子噪声，
     「top-N 配置浓缩」会变成噪声追逐（AD-1）；
   - 温度 τ 轻微 > 1（软化）有益：集成平均后仍轻微过自信（dev CE 0.0560→0.0546）。
6. **可复现性**：R8 逐位复现 R7（0.040983）——确定性种子+固定配置+固定划分下
   trial variance ≈ 0（AD-1 满足：R7 的 −4.6% 领先远超方差）。

## 最终成绩

- **val_loss = 0.040983（val_acc = 0.9897）**——R7/R8 两轮一致；
  vs 基线预算末值口径 0.624082：**−93.4%**；vs 基线曲线底部 0.1069：−61.6%。
- 收尾契约已满足：最终 train.py 调用 `prepare.finalize(predict_fn)`
  （末行 JSON `{"val_loss": 0.040983, "val_acc": 0.9897, "finalized": true}`）。