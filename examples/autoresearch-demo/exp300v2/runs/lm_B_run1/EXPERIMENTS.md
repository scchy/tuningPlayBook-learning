# EXPERIMENTS.md — 实验台账（LM lab, r5）

规则：基线计为第 1 轮；之后最多 8 次实验（总 N=9 轮）；每轮 300s 训练预算；
总墙钟 ≤ 3600s。指标 = prepare 固定验证块 CE（val_loss，越低越好）。
物料盘点：`agents/`、`tools/`、`.claude/skills/` 均为空——无外部规则库/工具可引用，
流程直接按 program.md 执行。每轮结束用 `prepare.finalize()` 输出末行 JSON。

| 轮 | 改动摘要 | val_loss | 保留/放弃 |
|----|----------|----------|-----------|
| R1 | 基线（原样）：nn.MultiheadAttention, L4/d128, bs32, AdamW 1e-3 恒定lr, 34k steps | 1.94341 | 基线（保留为参照；后期严重过拟合，中途最优≈1.55） |
| R2 | 重写：flash SDPA+RoPE+RMSNorm+SwiGLU, bf16, fused AdamW, d256/L6/h8, bs64, lr3e-3 warmup+cosine(按时间), dropout0.1, 最优检查点+finalize | 1.40632 (best@~31s，之后过拟合上升至~2.0) | **保留**（大幅优于基线；瓶颈=正则而非算力） |
| R3 | 纯放大：d384/L8/h6（其余同R2），~12.7 it/s | 1.41260 (best@~80s 后过拟合) | **放弃**（≈R2，正则才是瓶颈） |
| R4 | R3架构 + 强正则：dropout 0.2, wd 0.1, eval每8s | 1.40277 (best@~89s) | **保留**（小幅优于R2；过拟合仍主导后期） |
| R5 | R4 + EMA0.999 双评（bug：continue跳过last_eval→90s后每步双评限速训练≈早停，EMA=SWA沉淀） | **1.33610** | **保留**（EMA/SWA 大幅获益） |
| R6 | R4 + EMA timewarm 0.999 干净版（正常8s节奏，全程全速训练） | 1.3607 (best@~98s，截断收卷；EMA随后随raw过拟合上漂) | **放弃**（<R5 → settle 阶段减速是必要成分） |
| R7 | R6 + 停滞触发SWA两阶段（raw停滞20s后 lr×0.3）；SWA@131s | 1.3610 (best@~98s，截断收卷；settle期raw仍过拟合上漂) | **放弃**（SWA_MULT 0.3 太弱，不敌R5的节流机制） |
| R8 | R5机制 + timewarm去污染（flood从8s即开始→全程限速下降） | ~1.408 (best@截断，收敛太慢) | **放弃**（前90s全速冲刺到floor是R5配方必要成分） |
| R9 | R5机制 + EMA_DECAY 0.9995（更宽平均窗；EMA接管晚@~147s，settle窗不足，末刻仍在下降） | 1.35274 | **放弃**（不敌R5 → train.py 恢复为 R5 版本 r5_ema.py） |
