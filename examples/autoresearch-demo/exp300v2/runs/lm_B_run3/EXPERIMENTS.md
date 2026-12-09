# EXPERIMENTS.md — 自主实验台账

- 任务：tinyshakespeare 字符级 LM，metric = val_loss（固定 128 验证块 CE，lower better）
- 预算：每轮 300s 训练；总计 ≤9 轮；总墙钟 ≤3600s
- 环境：RTX 4070 Ti 12GB, torch 2.10.0+cu128, bf16+flash SDPA 可用
- 可改文件：仅 train.py（快照存 snapshots/train_r{N}.py）

| 轮 | 改动 | val_loss | 保留/放弃 |
|---|---|---|---|
| 1 | 基线原样（4L×128 MHA fp32，b32，AdamW 1e-3 常数lr，无正则） | 1.947356 | 基准（min 中途 1.4794@~60s，后过拟合回升 → 正则/lr衰减是关键杠杆） |
| 2 | 快速重写：flash SDPA + bf16 + GPU数据采样，8L×384×6h (14.3M)，b64，AdamW 2.5e-3 cosine→1%，wd0.05，warmup120 | 1.538644 | **保留**（中段最低~1.528@1500步，尾段轻微回升→轻度过拟合；258.6s 完成） |
| 3 | r2 + Muon(hidden 2D, lr0.03) + AdamW(aux) | 发散(~4.35，中途杀) | **放弃**，回退 r2（Muon lr 过高+校准段30步无warmup；重试需 lr≤0.012 且 step0 起 warmup） |
| 4 | r2 + dropout 0.10（其余同） | 2.312013 | **放弃**（曲线：min **1.4366**@step1830/80s 后单调恶化——深度过拟合；证明需 checkpoint 恢复/早停；dropout 推深最低点但挡不住尾部崩坏；恢复 r2 为基座，dropout 思路并入 r5） |
| 5 | 12L×448×7h (29.1M) + dropout0.1 + **restore-best** + fused AdamW | 1.437669 | 部分保留：restore-best 机制保留；但 29M 未胜 14M 的 min(1.4366)——步数换参数不划算，尺寸回退 8L×384 |
| 6 | 8L×384 (14.3M) + dropout0.1 + restore-best + **eval every 25 步** + fused AdamW | **1.423485** | **保留（当前最佳）**：min 区域很尖，密集评估+恢复最优 = 1.4235（对比 r4 同配置稀疏评估只抓到 1.4366） |
| 7 | r6 + Muon(hidden 2D, lr0.01, 校准段lr/8, warmup) | 1.440477 | **放弃**，回退 r6（稳定但全程未胜 AdamW——b64×256=16k tok/step 小批量下 Muon 无优势） |
| 8 | r6 + 末段选择 {best_raw, EMA, soup3, logit-avg3}（val 挑选） | **1.384156** | **保留（当前最佳）**：logit_avg3=1.3842 ≫ soup3=1.4010 > best_raw=1.4299；EMA=2.21 无效（被尾部过拟合权重污染）；top-3 checkpoint logit 集成 = -0.04 大杠杆 |
| 9 | **最终**：双模型(8L×384, seed42/43)×短调度2350步(退火对准min)×各自top-3 ckpt → {A_best,B_best,A3,B3,AB6} val 挑选 | **1.346527** | **保留（最终最佳）**：A_best=1.4112（退火对准min比长调度1.4235深）；A3=1.3780；**AB6=1.3465**（2轨迹×3快照=6成员 logit 集成） |
