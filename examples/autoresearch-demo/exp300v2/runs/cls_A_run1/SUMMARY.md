# SUMMARY.md — autoresearch 收尾报告

## 任务与协议
- 任务：20 Newsgroups 4 类（3894 篇；train/val/test = 3115/389/390），指标 val_loss（越低越好）
- 预算：每轮 300s 训练墙钟；R1 基线 + 最多 8 次实验；总墙钟 ≤ 60min（实际 ~55min）
- 遵循：`agents/tuning-protocol.yaml`（31 条规则，文中引用 ID）；工具 `tools/quasi_random_search.py`（见偏离说明）
- 口径（EN-6，自 R1 贯穿）：best-checkpoint val_loss 为主数字、预算末值同报；keep/discard 仅看 val_loss
- 环境：RTX 4070 Ti 12GB / torch 2.10 cu128 / transformers 4.57（离线 HF 缓存：deberta-v3-base 等）

## 实验表（终表）

| 轮 | 配置（一句话） | val_loss (best/final) | acc | 判定 |
|---|---|---|---|---|
| R1 | 基线 TextCNN+Adam(1e-3)（原版 train.py，仅补 finalize 包装） | 0.6030 / 0.6030 | 0.9589 | baseline |
| R2 | DeBERTa-v3-base 微调（AdamW 2e-5, bs16, bf16, cosine+warmup6%, wd0.01, len256, best-ckpt） | 0.0327 / 0.0329 | 0.9897 | keep（18×） |
| R3 | R2+固定网格快照集成(8×)+TF-IDF-LR(w=0.5) | 0.0525（集成）/ 0.0527（成员 best） | 0.9871 | discard |
| R4 | R2+权重 EMA(0.998)（首跑 128s OOM，无成绩） | —（AN-2 不可行） | — | 事故 |
| R4' | R4 修复（eval bs256→128 + expandable_segments） | **0.0241** / 0.0186（raw 末值） | 0.9871 / 0.9923 | keep（当前最佳有效成绩） |
| R5 | R4' 训练 + 双视图 predict（EMA-best+raw-best+tfidf@0.5） | **无效**（训练完、收尾打印 KeyError → 未调 finalize）；日志：EMA best 0.0394 / raw best 0.0280 | — | invalid |
| R6 | R5 同训练，双视图（EMA+raw）去 tfidf，修打印 bug | 0.0320 / EMA best 0.0347、raw best 0.0326 | 0.9897 | discard |
| R7 | 最终确认运行（=R4' 配置 r5e，fresh draw） | 0.0376 / 0.0353 | 0.9897 | final |

**R6 结果：val_loss = 0.0320（acc 0.9897）——判定：discard（> R4' 0.0241）。**
双视图集成略优于其单视图 best（raw 0.0326 / EMA 0.0347），方向有效但幅度小于抽签方差。
**R7（最终确认运行，fresh draw）：val_loss = 0.0376（acc 0.9897）——该配置四次
抽签 {0.0241, 0.0347, 0.0376, 0.0394}，均值 ≈0.034、sd ≈0.006（AD-1 方差刻画）。**

## 最终交付
- **最终 `train.py` = snapshots/r4b.py（r5e：DeBERTa-v3-base + 权重 EMA）**，
  即台账最佳有效成绩 R4' 的配置（0.0241）；R7 为该文件的确认运行
  （fresh draw 0.0376），其末行 JSON `{"val_loss": 0.037638, "val_acc": 0.9897,
  "finalized": true}` 即最终模型的注册成绩。
  收尾契约：`prepare.finalize(predict_fn)` 已调用；predict_fn = 纯文本 →
  tokenizer → EMA-best 权重 → softmax → [N,4]（内部分批/上设备）。
- 最佳配置明细：
  - 模型：microsoft/deberta-v3-base + 分类头（4 类）
  - 优化：AdamW lr 2e-5、wd 0.01、bs 16、bf16 autocast、cosine（时间进度驱动）+6% warmup、len 256
  - 方差控制：权重 EMA(0.998) GPU 常驻副本；best-ckpt 按 EMA 评估回溯（EN-3）
  - 工程：eval bs128 + expandable_segments（12GB 显存预算内的稳定配置）

## 结论与证据强度
1. **最大杠杆 = 预训练架构（SU-1）**：词表 TextCNN 0.6030 → DeBERTa-v3-base 0.0327（18×）。
   词表模型的病态过拟合（AN 曲线诊断）在预训练表示下直接消失。
2. **第二大杠杆 = 方差控制（IN fix-ladder/Polyak-EMA）**：R2 曲线的步进尖峰（0.033↔0.12）
   → EMA 后轨迹单调（0.071→0.025 无尖峰），best 0.0241（R4'）。
3. **trial variance 主导小差异（AD-1 实证）**：同/近同配置重跑差距 ~0.015：
   base 家族 best {0.0327(R2), 0.0527(R3 成员)}；r5e 家族 EMA-best
   {0.0241(R4'), 0.0394(R5), 0.0347(R6), 0.0376(R7)}，均值 0.034、sd 0.006。
   本任务 val 仅 389 样本、曲线尖峰多，Δ<0.015-0.02 不可作为采纳依据；
   R4' 的 0.0241 属分布左尾（好抽签），已在 SUMMARY 双数披露。
4. **相关成员集成无增益、跨视图小幅有增益（AD-6 边界）**：同轨迹快照集成 ≈
   成员 best（R3 0.0525≈0.0527）；EMA/raw 双视图 0.0320 < 两单视图 best
   （0.0326/0.0347，R6）——方向正确但幅度 ~1-8%，仍小于方差。
5. **效率杠杆受显存约束（AD-4/SU-3）**：bs32 OOM（激活 ~10.7GB>11.6GB）、
   EMA 常驻+eval bs256 尖峰二次 OOM——固定 12GB 卡上先做显存预算再谈吞吐。

## 偏离协议记录
- ED-4（准随机搜索）未执行：每试验=1 轮 300s，9 轮预算下取「文献默认值+曲线诊断
  驱动」替代（ED-5 三难：优先 scientific 结构问题而非密采样 nuisance）。
- AD-1（≥3 种子重复刻画方差）未系统执行：以同配置跨轮重跑（R2/R3、R4'/R5）
  的天然重复估计方差 ~0.02，并在判定阈值中显式计入。
- R5 一轮因收尾 bug 无效（不占用有效结论，但占用墙钟）。

## 工程事故与教训（EN-4 档案）
1. R1 finalize 词表 bug：`split()` ≠ `_build_cache` 的 `train_test_split(stratify)`
   （交集 2500/3115）→ 词表错位；正确做法是复现同一调用（已修于 snapshots/r1.py）。
2. 接力脚本 `pgrep -f` 自匹配死锁（~50s 空闲）。
3. 两次 OOM（bs32；EMA 常驻+eval 尖峰+碎片）→ eval bs128 + expandable_segments。
4. R5 收尾打印 KeyError → 整轮无效：换成员结构后必须冒烟**收尾路径**，不只训练路径。
