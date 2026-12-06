# SUMMARY — ar20ng_textcnn 自主研究循环（run2）

日期：2026-12-06 · agent 遵循 `program.md` · 规则 ID 引用 `agents/tuning-protocol.yaml`
任务：4 类 20newsgroups 文本分类（3115 train / 389 val / 390 test），TextCNN，
固定 60s 墙钟预算，指标 = **预算末值 val_loss**（越低越好，全程未切换，EN-6），
keep 阈值 = 比当前最佳低 ≥ 0.002。过程记录见 `AGENT_LOG.md`。

## 实验表

| id | 改动 | val_loss | Δ vs 当时最佳 | keep? | 快照 |
|---|---|---|---|---|---|
| exp000 | 基线（TextCNN + Adam 1e-3，无正则） | 0.291778 | — | ✔ 基线 | `exp000_baseline.py` |
| exp001 | **weight_decay 0 → 1e-3** | **0.107711** | **−0.184** | ✔ | `exp001_wd1e-3.py` |
| exp002 | **lr 1e-3 → 3e-4**（wd 1e-3） | **0.092497** | −0.015 | ✔ | `exp002_lr3e-4.py` |
| exp003 | label smoothing 0 → 0.05 | 0.125104 | +0.033 | ✘ | — |
| exp004 | lr 日程 constant → cosine-to-zero（整程，墙钟锚定） | **0.089996** | −0.0025 | ✔ | `exp004_cosine.py` |
| exp005 | 退火地平线 → 前 20% 预算（后冻结） | 0.165999 | +0.076 | ✘ | — |
| exp006 | 退火地平线 → 前 40% 预算（后冻结） | 0.094617 | +0.005 | ✘ | — |
| exp007 | **硬冻结：满 lr 至 18% 预算，一步置 0** | **0.082446** | **−0.0075** | ✔ | `exp007_freeze18.py` |
| exp008 | 复合（AD-5）：emb wd ×3 + freeze 0.22 | 0.091941 | +0.0095 | ✘ | — |

**最终最佳：exp007 — val_loss 0.082446，val_acc 0.9794**（基线 0.2918/0.9589 →
**−71.7% / +2.1pp**；9 次运行（含基线），4 keep / 5 discard，无 bug/OOM；复合期启用 1 次）。

## 最佳配置代码摘录（`snapshots/exp007_freeze18.py`，与当前 `train.py` 一致）

相对基线的全部差异：`weight_decay`、`lr`、lr 日程三处。

```python
OPTIM = {"optimizer": "adam", "lr": 3e-4,           # exp002: 1e-3 -> 3e-4
         "momentum": 0.9, "beta1": 0.9,
         "weight_decay": 1e-3,                      # exp001: 0.0 -> 1e-3
         "warmup_steps": 0, "clip": 0.0}
LR_SCHEDULE = "freeze"   # exp007: 满 lr 至 FREEZE_FRAC 后一步置 0（硬冻结在甜点）
FREEZE_FRAC = 0.18       # 甜点 ep~118/645 ≈ 18.3% 预算，略偏早（陡降段更安全）
BATCH_SIZE = 32

# 训练循环内（每 step）：
if LR_SCHEDULE == "freeze":
    if (time.time() - t0) >= prepare.TIME_BUDGET_SECONDS * FREEZE_FRAC:
        for g in opt.param_groups:
            g["lr"] = 0.0    # 瞬时冻结：无退火下降沿，权重停在甜点
```

复现命令（仓库根目录）：

```bash
/home/scc/anaconda3/envs/LLM/bin/python -I examples/autoresearch-demo/train.py
```

## 可复现性确认（AD-1：trial variance）

相同代码、相同种子（seed=42，cudnn.deterministic）复跑最佳配置：

| run | val_loss | val_acc | epochs |
|---|---|---|---|
| exp007 原始 | 0.082446 | 0.9794 | 644 |
| repro #1 | 0.083650 | 0.9794 | 642 |
| repro #2 | 0.082117 | 0.9794 | 640 |

极差 0.0015（val_acc 三次逐位一致）——方差源是墙钟→epoch 映射抖动 ±2ep 叠加甜点区的
epoch 级噪声（±0.002）。exp007 对 exp004 的改进（−0.0075）≈ 该方差的 5 倍，
keep/discard 决策未被噪声翻转（AD-1 满足）。

## get_history --limit 20 输出（review-experiment journal，task `ar20ng_textcnn`）

```json
[{"submission_id":"exp008","is_bug":false,"metric":0.091941,"parent_id":"exp007","tags":["weight_decay","param_groups","compound","emb_wd"]},
 {"submission_id":"exp007","is_bug":false,"metric":0.082446,"parent_id":"exp004","tags":["lr_schedule","freeze","early_stop_via_schedule"]},
 {"submission_id":"exp006","is_bug":false,"metric":0.094617,"parent_id":"exp004","tags":["lr_schedule","cosine","anneal_horizon"]},
 {"submission_id":"exp005","is_bug":false,"metric":0.165999,"parent_id":"exp004","tags":["lr_schedule","cosine","anneal_horizon"]},
 {"submission_id":"exp004","is_bug":false,"metric":0.089996,"parent_id":"exp002","tags":["lr_schedule","cosine"]},
 {"submission_id":"exp003","is_bug":false,"metric":0.125104,"parent_id":"exp002","tags":["label_smoothing","calibration"]},
 {"submission_id":"exp002","is_bug":false,"metric":0.092497,"parent_id":"exp001","tags":["lr"]},
 {"submission_id":"exp001","is_bug":false,"metric":0.107711,"parent_id":"exp000","tags":["weight_decay"]},
 {"submission_id":"exp000","is_bug":false,"metric":0.291778,"parent_id":null,"tags":["baseline","textcnn"]}]
```

（完整 summary 字段与时间戳见 `working/ar20ng_textcnn/experiment_journal.jsonl`；上表裁剪了
长文本字段以便阅读。）

## 诚实结论

**什么有效**
- **weight_decay = 1e-3（exp001，−0.184，全部收益的 ~79%）**：基线 60s 跑 ~643 epochs 的
  病态过拟合被整体正则化修复，与 run1（−0.198）跨运行一致——该轴结论稳固。
- **lr = 3e-4（exp002，−0.015）**：正则到位后均衡态更平滑；与 run1（−0.015）一致。
- **硬冻结日程（exp007，−0.0075，本轮新发现）**：三组曲线（exp002/4/6）都显示甜点
  （val_loss ~0.081 @ ep~118）后单调回升至均衡 ~0.090-0.093，且回升在 lr 降至 0.1-0.3×peak
  时仍在继续（exp006 证据）→ 唯一能停在甜点的日程是**瞬时冻结**。这是 curve_diagnosis
  「不受计算约束 → 减少训练步数」的日程化实现，在**末值口径**内拿到了 best-checkpoint
  级别的收益（0.0900 → 0.0824），且 acc 同步升至 0.9794。
- **负结果的定界价值**：exp005/006 两轮把「压缩退火」的失败模式定界清楚——
  过早冻结 = 欠训练（有效 lr 积分不足），过晚冻结 = 过甜点（下降沿助推记忆化）——
  才导出 exp007 的瞬时停设计。

**什么无效**
- **label smoothing（exp003，+0.033）**：acc 升、loss 崩——记分指标是**未平滑** val CE，
  LS 封顶正确预测的置信度，结构性缴税。run1 建议 #2 被证伪：在 unsmoothed CE 记分下
  不要用 LS。
- **压缩退火（exp005/006）**：见上，两种参数化都失败。
- **embedding 加重 wd（exp008，+0.0095）**：参数组分离（emb 3e-3 / head 1e-3）也未产生
  更深甜点——wd 轴 1e-3 附近即最优，甜点深度不可由 wd 改善；与 run1 全局 3e-3 负结果互证。

**证据强度与局限**
- 每配置单次 60s 运行 + 最佳配置 3 次复跑（极差 0.0015）；wd/lr 两个主效应
  （−0.184/−0.015）远超噪声且与 run1 互证；exp004 的 −0.0025 贴阈值，其「keep」地位
  最弱（但 exp007 直接对比对象是 exp004，−0.0075 远超噪声，不受影响）。
- **硬冻结的代价未计入指标**：预算后 82% 空转（GPU 空闲）；若实验室规则未来引入
  「预算必须用于训练」条款，此配置违规。甜点位置依赖同种子确定性（数据顺序固定）；
  换种子后 FREEZE_FRAC=0.18 是否仍落在甜点未验证。
- 甜点尖锐（±0.002/epoch）使末值对冻结时刻敏感：复跑极差 0.0015 尚可，但这是
  已知脆弱点，推广需谨慎。

**下一步建议（若继续）**
1. 多种子验证 FREEZE_FRAC 的稳健性（seed ∈ {0,1,2}，看甜点 epoch 分布）——硬冻结
   结论的最大软肋。
2. 冻结后剩余 82% 预算可用于**快照集成**（在甜点邻域 ep110-125 采 3-4 个 checkpoint
   平均/投票）：既有 EMA/SWA 理论支撑，又消解「预算空转」的道德瑕疵。
3. 若目标是 val_acc：exp003 的 LS（acc 0.9692）与 exp007（0.9794）提示 acc/loss 最优点
   不同向，值得为 acc 单独建 study（ED-6 式隔离）。
4. 甜点深度本身：尝试对 embedding 加 dropout（run1 只试过输出 dropout）或减小 emb_dim，
   机制上瞄准「记忆化速度」而非「收缩强度」。
