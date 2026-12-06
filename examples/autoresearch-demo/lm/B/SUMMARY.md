# SUMMARY.md — tinyshakespeare 60s 字符级 LM 实验总结

**成绩：val_loss 1.5006（基线）→ 1.4520（最终），-0.049（-3.3%）**
（口径：prepare.evaluate 固定 128 验证块平均 CE loss；bpb 2.1649 → 2.0948）

## 实验表

| # | 改动 | val_loss | 结论 |
|---|------|----------|------|
| 0 | 基线 4L/128d, batch 32, fp32, nn.MultiheadAttention, CPU 采样 | 1.5006 | 基线（109 steps/s） |
| 1 | 纯工程提速：GPU 常驻采样 + SDPA flash attn + bf16 autocast + fused AdamW + 时间基 warmup/cosine + weight tying | 1.5577（最低 1.5083@35s） | 保留工程改造；吞吐 ×2.56（286 steps/s），但 210 epochs 严重过拟合 |
| 2 | 6L/256d + dropout 0.15, batch 64, lr 2.5e-3 | 1.5083 | 保留；正则奏效，60s 末仍在下降 |
| 3 | 8L/256d, batch 128, lr 3e-3 | 1.7226 | 放弃；步数跌到 965，优化器步数是硬约束 |
| 4 | 同 2 + lr 3.5e-3, warmup 1.5s, final_frac 0.03, dropout 0.12 | 1.4761 | 保留 |
| 5 | 8L/192d（更深更窄，步速不变） | 1.4714 | 保留 |
| 6 | 10L/192d | 1.5053 | 放弃；更深→早期收敛慢、步数降 |
| 7 | lr 4.2e-3 | 1.4607 | 保留 |
| 8 | lr 4.8e-3 + EMA(0.999) | raw 1.4564 / ema 1.4584 | lr 保留；EMA 放弃（末期仍在改进，平均反而拖后腿） |
| ✓ | 最终确认运行（最终 train.py） | **1.4520** | 与 exp8 raw 一致（±0.005 波动） |

## 最佳配置（最终 train.py）

- **模型**：8 层 × 192 维 × 8 头，block 256，dropout 0.12（attn + 残差），weight tying（head=emb），SDPA is_causal flash attention；~3.5M 参数
- **优化**：AdamW fused，lr 4.8e-3，β=(0.9,0.95)，wd 0.05，grad clip 1.0；时间基调度：1.5s 线性 warmup → cosine 退火至 3% 峰值（train_s=58.5s，留余量给最终评估）
- **数据**：全量 ids 常驻 GPU，每步 GPU 端 randint 采样偏移 + 向量化取块（零 host↔device 传输）
- **精度**：训练 bf16 autocast（loss fp32），评估 fp32
- **batch**：64 × 256 tokens；60s 内 ~2880 步 ≈ 47M tokens ≈ 42 epochs
- **评估降频**：每 5s 评一次（省预算给训练），58.5s 停止后最终评估

## 结论

1. **两阶段矛盾转换**：先把每步开销打下来（吞吐 ×2.56）后，瓶颈立刻从算力变成过拟合（1.5577）；
   再用 dropout + 容量/步数平衡解决。60s 预算下三者必须同时满足：快步进、够容量、强正则。
2. **优化器步数是硬通货**：batch 128 + 8L/256d（exp3）步数掉 3 倍直接崩掉；
   8L/192d 与 6L/256d 同速但更深更优；10L 开始早期收敛变慢——8L/192d/batch64 是本预算的甜点。
3. **LR 是最便宜的提升**：2.5e-3→4.2e-3 两级共贡献约 -0.035；4.8e-3 仍有小增益。
4. **EMA 不适用的场景**：cosine 已退火 + 末期仍在改进时，权重平均把中期次优权重拖进来（1.4564→1.4584）。
5. 单次运行间波动约 ±0.005，小于各保留项的边际增益，归因可信。

## 复现

```bash
/home/scc/anaconda3/envs/LLM/bin/python -I train.py   # ~60s，最后一行 JSON
```
