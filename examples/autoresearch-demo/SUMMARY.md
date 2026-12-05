# SUMMARY — ar20ng_textcnn 自主研究循环

日期：2026-12-05 · agent 遵循 `program.md` · 规则 ID 引用 `agents/tuning-protocol.yaml`
任务：4 类 20newsgroups 文本分类（3115 train / 389 val / 390 test），TextCNN，
固定 60s 墙钟预算，指标 = 最终 **val_loss**（越低越好），keep 阈值 = 比当前最佳低 ≥ 0.002。

## 实验表

| id | 改动（单变量） | val_loss | Δ vs 当时最佳 | keep? | 快照 |
|---|---|---|---|---|---|
| exp000 | 基线（仓库给定 TextCNN + Adam 1e-3，无正则） | 0.304326 | — | ✔ 基线 | `exp000_baseline.py` |
| exp001 | dropout 0.0 → 0.5 | 0.304622 | +0.0003 | ✘ | — |
| exp002 | **weight_decay 0 → 1e-3** | **0.106369** | **−0.198** | ✔ | `exp002_wd1e-3.py` |
| exp003 | weight_decay 1e-3 → 1e-2 | 0.228908 | +0.122 | ✘ | — |
| exp004 | weight_decay 1e-3 → 3e-3 | 0.113315 | +0.007 | ✘ | — |
| exp005 | **lr 1e-3 → 3e-4**（wd 1e-3） | **0.090947** | **−0.015** | ✔ | `exp005_lr3e-4.py` |
| exp006 | lr 3e-4 → 1e-4 | 0.090221 | −0.0007（<阈值） | ✘ | — |
| exp007 | emb_dim 64 → 128 | 0.122226 | +0.031 | ✘ | — |
| exp008 | kernel_sizes (3,4,5) → (2,3,4,5) | 0.091712 | +0.0008 | ✘ | — |

**最终最佳：exp005 — val_loss 0.090947，val_acc 0.9692**（相对基线 **−70%**，8 次实验，2 keep / 6 discard，无 bug/OOM）。

## 最佳配置代码摘录（`snapshots/exp005_lr3e-4.py`，与当前 `train.py` 一致）

```python
# 相对基线的全部差异只有两个数值：
HIDDEN = {"emb_dim": 64, "n_filters": 50, "kernel_sizes": (3, 4, 5),
          "dropout": 0.0}                      # 模型结构不动
OPTIM = {"optimizer": "adam", "lr": 3e-4,      # 1e-3 -> 3e-4  (exp005)
         "momentum": 0.9, "beta1": 0.9,
         "weight_decay": 1e-3,                 # 0.0  -> 1e-3   (exp002)
         "warmup_steps": 0, "clip": 0.0}
BATCH_SIZE = 32
```

复现命令（仓库根目录）：

```bash
/home/scc/anaconda3/envs/LLM/bin/python -I examples/autoresearch-demo/train.py
```

## 可复现性确认（AD-1：trial variance）

相同代码、相同种子（seed=42，cudnn.deterministic）复跑最佳配置 3 次：

| run | val_loss | val_acc | epochs |
|---|---|---|---|
| exp005 原始 | 0.090947 | 0.9692 | 636 |
| repro #1 | 0.092101 | 0.9666 | 641 |
| repro #2 | 0.090736 | 0.9692 | 669 |

极差 0.0014（std ≈ 0.0007），来源是墙钟预算下末 epoch 数的抖动——**噪声地板 ~±0.001，
小于 keep 阈值 0.002**，循环中的 keep/discard 决策未被噪声翻转（exp005 的 −0.015 改进
远超该方差，AD-1 满足）。

## get_history --limit 20 输出（review-experiment 日志，task `ar20ng_textcnn`）

```json
[{"submission_id":"exp008","is_bug":false,"metric":0.091712,"parent_id":"exp005","tags":["kernel_sizes","architecture"]},
 {"submission_id":"exp007","is_bug":false,"metric":0.122226,"parent_id":"exp005","tags":["capacity","emb_dim"]},
 {"submission_id":"exp006","is_bug":false,"metric":0.090221,"parent_id":"exp005","tags":["lr"]},
 {"submission_id":"exp005","is_bug":false,"metric":0.090947,"parent_id":"exp002","tags":["lr"]},
 {"submission_id":"exp004","is_bug":false,"metric":0.113315,"parent_id":"exp002","tags":["weight_decay"]},
 {"submission_id":"exp003","is_bug":false,"metric":0.228908,"parent_id":"exp002","tags":["weight_decay"]},
 {"submission_id":"exp002","is_bug":false,"metric":0.106369,"parent_id":"exp000","tags":["weight_decay"]},
 {"submission_id":"exp001","is_bug":false,"metric":0.304622,"parent_id":"exp000","tags":["dropout"]},
 {"submission_id":"exp000","is_bug":false,"metric":0.304326,"parent_id":null,"tags":["baseline","textcnn"]}]
```

（完整 summary 字段见 `working/ar20ng_textcnn/experiment_journal.jsonl`；上面为便于阅读做了字段裁剪。）

## 诚实结论

**什么有效**
- **weight_decay = 1e-3（exp002，−0.198，全部收益的 ~93%）**。基线 60s 跑 ~700 epochs，
  曲线呈典型「验证损失中途开始上升」的病态过拟合（curve_diagnosis），
  对 1.41M 参数中占 91% 的 embedding 施加持续 L2 收缩立竿见影：尾部爬升消失，
  val_loss 从 0.304 → 0.106。wd 轴四点定界（0/1e-3/3e-3/1e-2 = 0.304/0.106/0.113/0.229），
  1e-3 在对数轴上近似最优、不贴边（AN-1 检查通过）。
- **lr = 3e-4（exp005，−0.015）**。正则到位后降低学习率使均衡态更平滑、val_acc 同步上升；
  再降到 1e-4 收益 <0.001（趋平），3e-4 即可。

**什么无效（同样是有价值的结论）**
- dropout 0.5 单独使用对最终 val_loss 无改善（acc +0.005 / loss +0.0003）——
  700-epoch 记忆化面前，dropout 不改变置信度校准。
- 容量轴全线失败：emb 128 过拟合（+0.031）；提示 3115 docs 小数据上 emb 64 已是甜点。
- bigram 卷积核（k=2）：acc +0.005 但 loss +0.0008——**指标是 val_loss 时，
  改善分类边界 ≠ 改善校准**，两者冲突时服从记分指标。

**证据强度与局限**
- 每个结论基于单次 60s 运行；最佳配置复跑 3 次极差 0.0014，主结论（wd、lr）的效应量
  远超噪声，但「3e-4 vs 1e-4」「(3,4,5) vs (2,3,4,5)」级别的差异在噪声地板附近，
  不构成可靠排序。
- 指标为最终 epoch 的 val_loss（无 best-checkpoint 回溯），末段 epoch 间抖动 ±0.002
  直接进入记分——这是本实验设计固有的噪声源。

**下一步建议（若继续）**
1. 在 lr 3e-4 附近对 wd 做一次 2 维联合细化（如 wd ∈ {3e-4, 1e-3, 3e-3} × lr ∈ {2e-4, 3e-4, 5e-4}，
   用 `tools/quasi_random_search.py` 生成，ED-4）——两轴存在弱耦合的可能。
2. 试 label smoothing（0.05–0.1）：val_loss 受校准主导，这是尚未触碰的校准正则。
3. 若目标是 val_acc：bigram 核与 dropout 值得组合重评（两者都升 acc）。
4. 更换优化器（SGD+momentum / Adam β1）需按 ED-6 建独立 study 各自调 lr，预算应 ≥6 次试验。
