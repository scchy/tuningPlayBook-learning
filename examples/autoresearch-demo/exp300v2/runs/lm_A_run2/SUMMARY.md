# SUMMARY.md — autoresearch 收尾报告（tinyshakespeare char-LM，300s/轮）

## 设置

- 任务：字符级 LM（~1.11M chars，vocab 65），指标 = prepare 固定 128 val 块 CE（val_loss，越低越好）
- 预算：每轮训练 300s；总墙钟 60min；N≤9 轮 —— **实际 7 轮，墙钟 ~56min**
- 环境：RTX 4070 Ti 12GB / PyTorch 2.10.0+cu128 / bf16 + flash SDPA / fused AdamW
- 流程依据：`agents/tuning-protocol.yaml`（规则 ID 逐轮见 EXPERIMENTS.md）；
  技能 tuning-playbook + fast-dl-training 已在实验前加载
- 运行：`/home/scc/anaconda3/envs/LLM/bin/python -I train.py`；最终版结束前调用 `prepare.finalize(predict_fn)`

## 实验表（7 轮 + 1 次不计轮的无效尝试）

| 轮 | 改动 | val_loss | 保留/放弃 |
|---|---|---|---|
| R1 | 基线 4L×128（nn.MHA, bs32, AdamW 1e-3, 无 dropout, 每 25 步评估） | 1.9572（过程中最优 ~1.479@45–85s） | 基线；病态过拟合确诊 |
| R2 | 吞吐重建（GPU 常驻数据/SDPA/bf16/fused AdamW/评估 25→200 步）+ 8L×384 + dropout0.15/wd0.05 + cosine + EMA/best-ckpt 回溯 | 1.3720 | 保留（AD-4/AD-5） |
| R3 | dropout 0.25 / wd 0.1 | 1.3637 | 保留（+0.008，边际小） |
| R4 | 自适应多成员集成（≤3 成员，子集 logits 平均）+ EVAL100 + EMA0.9995 | 1.3405 | 保留（AD-6，+0.023） |
| R5 | peak lr 3e-3 | 1.3363 | 保留（AN-1 上边界） |
| R6 | 成员机制 v2（更快触发/≤4 成员/lp 组合规则） | 1.3378 | 放弃（差值 < trial variance ~0.005，回滚） |
| R7 | peak lr 4e-3（其余同 R5） | **1.3230** | **保留 = 最终配置** |

无效尝试：R4 首发版因 `train_phase` 阶段相对时间 vs 绝对预算比较 bug 会超轮预算（~410s），启动 ~4min 后终止，修复并以 45s 探针验证，不计轮次。

## 最佳配置（= 最终 train.py）

- **模型**：8 层 × 384 embd（12 头）pre-LN GPT，无 bias，weight tying，GPT-2 缩放初始化，dropout 0.25
- **优化**：AdamW（fused，fp32 主权重），peak lr 4e-3，betas (0.9,0.95)，wd 0.1（仅 ≥2D 参数），
  warmup 2% 墙钟 + cosine→5%，grad clip 1.0，bs 64，bf16 autocast 前向
- **数据**：全量 ids GPU 常驻，`torch.randint` 偏移 + 向量化 gather 窗口（零 CPU 参与）
- **自适应多成员链**（AD-6）：成员 M0 训练至过拟合确诊（t>90s 且连续 2 次评估 EMA-val > 历史最佳+0.03）
  → 冻结其最佳权重，剩余预算以独立种子训练 M1、M2（各含完整 warmup+cosine）；R7 实际切分 144/139/17s
- **选择与收尾**：每 100 步全量固定 val 块评估 raw/EMA 双权重；EMA(0.9995) 恒优于 raw（~0.02-0.04）；
  终局在 7 非空子集 × 2 组合规则（logits 算术平均 / log-prob 几何平均）= 14 候选中取 val 最小者包成
  `predict_fn`，调 `prepare.finalize`（末行 JSON）。R7 选择 = M0+M1+M2 logits 平均
- **成绩**：val_loss **1.3230**（val_bpb 1.9087）；基线 1.9572 → 改善 **−0.634（−32%）**

## 关键结论

1. **固定墙钟下效率杠杆与模型改动同等优先**（AD-4 实证）：工程重建（GPU 数据、SDPA、bf16、
   fused AdamW、评估密度 25→100-200 步）+ 规模 1M→14M 参数 + 优化器默认值，同预算 300s 内
   val 从 1.957→1.372，贡献了全部改善的 ~80%。
2. **深度多 epoch 过拟合是首要瓶颈**：~370K tok/s 吞吐下 1.1M 字符 300s 内被过 ~100 遍；
   任何单模型的 val 底部都出现在预算前 21–30%（t=62–85s），之后单调恶化（train→0.27, val→2.7）。
   回溯最佳 + EMA（EN-3/EN-6）是硬收益；正则化只能小幅推迟底部（dropout 0.15→0.25 仅 +0.008）。
3. **过拟合触发后的尾段再利用（自适应成员链，AD-6）是结构性杠杆**：3 个独立成员的子集平均
   把 1.3637（单体）推到 1.3405；**未料发现**：几乎没训练的弱成员（17s，单体 CE 2.40）以 1/3
   权重进入平均时起「温度平滑」作用——对记忆化过自信的强成员去置信，pair 1.3467→triple 1.3230。
4. **lr 轴到 4e-3 仍未贴边**（2e-3→3e-3→4e-3 单调改善，AN-1）——若再有轮次，5e-3 值得试。
5. **噪声标定（AD-1）改变了决策**：同配置跨轮差 ~0.005（CUDA 非确定性），R6 的表面差异 0.0015
   据此判为噪声并回滚——避免了把噪声当改进。
6. **选择机制披露（EN-6）**：全程 best-checkpoint 口径贯穿；最终在 14 个候选上取最小，
   选择较重，test 复测存在 val>test 方向膨胀的风险（协议 300s 系列注记）；双数已逐轮披露于台账。

## 未及尝试（若预算允许的下一步）

- lr 5e-3 / Muon 优化器（modded-nanogpt 在同域证据强，但集成调试成本高，60min 内放弃）
- torch.compile（吞吐非瓶颈：过拟合主导，更多步数只会更早触底）
- 固定 3×100s 均分成员 vs 自适应触发的对照
