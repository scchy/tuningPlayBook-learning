# SUMMARY.md — autoresearch 会话总结（300s 预算 char-LM，RTX 4070 Ti）

## 任务与口径

- 目标：固定 300s 墙钟训练预算内最小化 `prepare` 固定验证块口径的 `val_loss`
  （char-level tinyshakespeare ~1.1M chars，vocab 65，block 256，128 固定验证块）。
- 评测通道：`prepare.finalize(predict_fn)` 末行 JSON（v2.1 契约，全部轮次均调用）。
  **口径（EN-6，自 R1 贯穿）**：headline = 预算末值模型（R5 起末值模型定义为 EMA 权重 /
  集成概率混合——训练过程的确定性组成部分，非 val 选择机制；每轮 raw/EMA、best/end 双数披露于 EXPERIMENTS.md）。
- 协议：`agents/tuning-protocol.yaml`（P/SU/ED/AN/IN/AD/EN 规则族），流程按 tuning-playbook skill，
  性能杠杆按 fast-dl-training skill（先诊断后杠杆；OOM 后的 batch 调整保持 tokens/s 等价）。
- 轮次：R1 基线 + R2-R8 共 7 轮完成实验（≤8 限）+ 2 次未完成启动（R5-OOM、R6-首发 lr-bug 中止重发）；
  每轮 300s；总墙钟 ≈ 47min ≤ 60min。

## 实验表

| 轮 | 配置要点 | val_loss (headline) | 备注 | 判定 |
|---|---|---|---|---|
| R1 | 基线：4L/d128 GPT（nn.MHA）、batch32、AdamW 1e-3 恒定、无正则 | 1.9572 | best 1.4794@6.7k 步后单调上行 | 基线 |
| R2 | 吞吐栈（TF32/SDPA/bf16/fused AdamW/GPU 常驻采样）+ 8L/d384 + batch256 + cosine | 4.9296 | best 1.5156@400 后爆炸 | 放弃 |
| R3 | + dropout0.15 / WD0.1 / 零初始化残差出口 | 2.4831 | best 1.4492@400 | 放弃 |
| R4 | dropout 0.2 / WD 0.15（正则轴单变量） | 2.1984 | best 1.4648@600 | 放弃 |
| R5 | 8L/d512@0.25、batch128、init0.02、**短视界退火（150s→0.5% 后 hold）+ EMA0.997** | 1.4871 | raw 1.5000；best 1.4375@88s | 保留 |
| R6 | **双成员时间分片集成**（2×150s 相位；成员 anneal~100s + 50s hold；EMA/成员；概率混合 log p̄） | **1.4007** | 成员 1.4336/1.4258 | **保留（冠军）** |
| R7 | 校时单变量：horizon 150→85s（单模型） | 1.4491 | end=best，215s hold 零退化（冻结机制验证） | 机制验证 |
| R8 | 3 成员 × 100s 相位（退火终点=相位末，无 hold） | 1.4802 | 成员 raw≈1.4375 但 EMA-end≈1.50 | 放弃（反证 hold=EMA 收敛窗） |

## 关键发现

1. **该任务在 4070 Ti 上不是算力受限，而是数据受限**：300s 可消化 40-300 epochs 的 1M 字符语料；
   val 的「记忆拐点」稳定出现在 ~26-40M tokens（26-40 epochs），与 Muennighoff 数据受限缩放律一致。
2. **end-of-budget 口径下，失败模式是「高 lr × 深度记忆」**：full-horizon cosine 的退火段救不回
   （R2 4.93 / R3 2.48 / R4 2.20，尽管各轮 best 都在 1.44-1.52）；容量越大、退化越快越狠。
3. **正则轴方向正确但改变不了结局**：dropout 0.15→0.2 只把弯点从 26M 推到 39M tokens。
4. **短视界退火（WSD-hold 变体）把 end 变成 best**（R5：1.96→1.49 量级；R7 证实 end=best 完美冻结）：
   anneal 在弯点（~88s）后不久收尾、其余时间 hold 在 ~0.5% lr。
5. **EMA 的收敛需要 hold 窗**（R8 反证）：EMA horizon ≈50s；退火一结束就断相会让 EMA 停在退火中段轨迹上
   （成员 raw 1.4375 → EMA-end 1.50）。R6b 的「100s 退火 + 50s hold」成员结构是三因素
   （成员质量 × EMA 收敛 × 集成规模）在 300s 内的实证最优。
6. **时间分片集成是同预算下一级收益**（AD-6；R6：1.487→1.401，溢价 −0.025）：
   独立 seed 成员概率混合（log p̄ 作 logits，CE 口径正确）。
7. 工程教训：25M@batch256 的 bf16 backward 激活 ~10GB → 12GB 卡 OOM（batch128 等价 tokens/s）；
   手写循环的 lr 必须**每步**更新（R6 首发每 100 步更新 → warmup 失效，80s 内中止重发）。

## 最佳配置（最终 train.py = snapshots/r6b_ens2_champ.py，即 R6b）

- **结构**：GPT-8L / d512 / 8 头 / MLP 4× / pre-LN / 学习式位置嵌入；
  emb/pos/head init std=0.02；attn.proj 与 mlp.down **零初始化**（残差出口）。
- **正则**：dropout 0.25（emb/attn 出口/mlp 出口），AdamW decoupled WD 0.15。
- **吞吐栈**：TF32、F.scaled_dot_product_attention(is_causal)、bf16 autocast、fused AdamW、
  语料 GPU 常驻 + GPU randint 采样（每步一次 gather，零 H2D）、监控 eval bf16 / finalize fp32。
- **优化**：AdamW lr 3e-3、β=(0.9,0.95)、warmup 80 步、batch 128、grad-clip 1.0。
- **300s 预算编排**：两个独立成员（seed 42/43）各占 150s 相位；相位内 cosine 3e-3→1.5e-5
  用 ~100s（horizon_frac 0.67）+ ~50s hold；每成员参数级 EMA(0.997)，相位末载入 EMA 权重。
- **推理**：predict_fn = 0.5·(softmax_A + softmax_B) 的 log（概率混合，fp32）。
- **成绩**：val_loss **1.4007**，val_bpb **2.0208**（finalize 末行 JSON）。

## 结论与遗留

- 相对基线 **1.9572 → 1.4007（−28.5%）**；相对全程任意轮次的 best 值（1.4375）也更低——
  冠军配置的 end 口径甚至优于此前所有轮次的 best 口径（EN-6 双数下无选择机制膨胀）。
- 机制排序（本任务、本预算）：**调度时序（对准弯点）> 集成 > EMA > 正则强度 > 容量 > 优化器变体**。
  Muon 已实现并冒烟验证（train_r5_muon.py）但未消耗轮次——弯点证据表明优化不是瓶颈，泛化才是（IN-4）。
- 遗留未试：更大相位多样性（dropout/结构异构成员）、4 成员×75s、checkpoint 平均替代 EMA、
  best-checkpoint 口径（EN-6 禁止中途切换，未采用）、test 集表现（harness 统一复测）。
