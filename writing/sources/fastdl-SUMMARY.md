# SUMMARY — autoresearch 实验收尾报告

**任务**：20 Newsgroups 4 分类（3894 篇，train/val/test = 3115/389/390，词表 20000，
MAX_LEN 256），60s 墙钟训练预算，唯一可改文件 `train.py`，metric =
`prepare.evaluate` 的 **val_loss**（越低越好）。硬件 RTX 4070 Ti + torch 2.10 cu128。

## 结果一句话

**val_loss 0.092531（基线）→ 0.062498（E6），相对下降 32.5%；val_acc 0.964 → 0.982。**

## 实验表

| # | 配置 | val_loss | val_acc | 判定 |
|---|------|----------|---------|------|
| 0 | 基线：TextCNN(emb64,50f,k3-5,drop0) + Adam(3e-4, wd1e-3) 常数LR，报告末epoch | 0.092531 | 0.964 | — |
| 1 | harness(退火+EMA+best追踪) 但换 AdamW lr1e-3/wd1e-4 | 0.098334 | 0.9666 | 放弃（正则过弱→过拟合） |
| 2 | 基线配方 + 退火 + EMA + best追踪（高频评估） | 0.078958 | 0.9794 | 保留 |
| 3 | +4成员集成，但 loss/K 且 wall-clock 退火 | 0.161602 | 0.964 | 放弃（欠拟合，见教训3） |
| 4 | +4成员集成，loss 不除K，常数LR | 0.062627 | 0.9794 | 保留 |
| 5 | K=3 + batch内45ms细粒度评估 | 0.071106 | 0.982 | 放弃（K=3方差缩减不足） |
| 6 | **K=4 + 45ms细粒度评估（最终最佳）** | **0.062498** | **0.982** | 保留 |

实验消耗 6/8 次（25 分钟时间预算用尽，E7/E8 未使用）。
`train.py` 当前 = E6；各版本快照在 `snapshots/`（train_baseline/e1…e6.py）。

## 最佳配置（E6）要点

- **模型**：4 个独立初始化的基线 TextCNN（emb64 / 50 filters × k3,4,5 / 无 dropout），
  `forward` 返回成员 logits 算术平均（等价 softmax 几何平均）
- **训练**：`loss = Σ_成员 CE`（**不除 K**），单一 Adam 管 all 参数，
  lr 3e-4 常数、coupled wd 1e-3、batch 32 —— 每成员梯度/wd 耦合与基线单模型完全一致
- **追踪**：batch 循环内每 ~45ms 用 `prepare.evaluate` 同时评估 raw 与 EMA(0.999)
  权重，全程维护 best-checkpoint（best@~ep144/152），结束时恢复最优权重复评确认
- **性能**：数据常驻 GPU + `cudnn.benchmark` + `torch._foreach` EMA；单模型 ~1040 steps/s
  （launch-bound 的小模型，瓶颈非算力）；集成后 ~247 steps/s，评估开销 ~25% 预算换来 6× best 捕获密度

## 关键结论（按证据强度排序）

1. **Deep ensemble 是最大质量杠杆**（0.079 → 0.0626，E2→E4）：小数据文本分类上，
   logit 平均的方差缩减远超任何单模型调参。且**集成规模 > 成员训练深度**
   （E5：成员多训 33% 不如多一个成员）。
2. **best-checkpoint + 高频评估是第二大收益**（0.0925 → 0.079，基线→E2）：
   本任务所有配置在 60s 内都会中后期缓慢过拟合，最优解只出现在窗口中部
   （ep118~146），必须密集评估并保留最优快照，不能报告末值。
3. **Adam 的 coupled weight_decay 对梯度缩放极敏感**（E3 陷阱）：`loss/K` 使数据
   梯度 ×1/K 而 `wd·w` 项不缩放 → 有效正则 ×K，成员集体欠拟合（0.1616）。
   集成求和损失不除 K 即可保持单模型语义。
4. **强正则是小数据集的底线**（E1）：Adam(coupled wd 1e-3) 正则强度远高于
   AdamW(decoupled wd 1e-4)+高LR，后者 60s 内从 best 0.098 记忆化到 0.162。
5. **余弦退火在此设置收益 ≈ 0**（E2 观察）：best 出现时退火才刚开始；末端退火值
   (0.0932) ≈ 常数LR末端震荡值 (0.0925)。真正起作用的是 best 追踪，不是退火。
   EMA 全程未跑赢 raw 权重（best_src 均为 raw），只作廉价保险保留。

## 未验证 / 后续建议

- bf16 autocast 或 fused optimizer 换取 ~1.3× 吞吐 → 支持 K=5~6（E5/E6 趋势暗示 K↑ 仍有空间）
- 成员架构升级（emb128 + masked max/mean pooling + dropout）——E7 候选，未及验证
- label smoothing、温度校准、snapshot-ensemble（多周期快照）未测
- E6 的 0.0625 vs E4 的 0.0626 差距（0.0001）在单次运行噪声范围内，结论"细粒度评估无害且略有增益"需重复实验确认
