---
name: fast-dl-training
description: 设计并优化 PyTorch 深度学习训练性能：为新训练代码应用数据管道、同步、AMP/compile 和评估设计清单；为已有慢训练先测量 train/eval/step 分解与 CPU/GPU/数据瓶颈，再选择缓存、DataLoader、同步消除、fused optimizer、AMP、torch.compile、CUDA Graphs 或 DDP，并做等价性与实测验证。Use when 开发新训练项目、写 training loop，或要求训练提速、诊断 epoch 慢/GPU 利用率低/dataloader bottleneck/PyTorch training speedup。Not for 纯 EDA/表格特征工程、推理/部署优化或不涉及训练代码的模型理论问答。
license: MIT
metadata:
  version: "1.0"
  owner: Scc_hy
---

# PyTorch 快速训练设计与性能诊断

两条主线：**新项目在写训练代码时落实性能设计**；**已有训练先建立基线、定位瓶颈，再选择优化杠杆**。数据、同步、launch、compute 和 eval 都可能是瓶颈，不能仅凭 GPU 利用率或既有案例直接下结论。

## 适用边界与优化分类

- 纯表格 EDA/特征配置交给 `eda-feature-scan` 或 `feature-engineer`;推理、服务部署和非训练优化不套用本流程。
- 把改动分为两类：**等价优化**保持数据语义、effective batch、学习率、优化器边界和评估口径;**性能/质量权衡**（子集 eval、降低精度、改变采样）必须显式说明并取得用户同意，不能伪装成等价优化。
- 不承诺未实测的加速倍数，不主动 kill 用户训练进程，不为提速新增未确认依赖。案例数字只用于校准假设，不能外推为收益保证。

## 1. 建立可复现基线

1. 记录硬件、PyTorch/CUDA 版本、模型与数据规模、batch/accum、effective batch、学习率、精度、worker 数、评估范围和随机种子。
2. 将 **train、数据等待、optimizer、eval、checkpoint/日志** 分开计时；记录 step 时间、吞吐、显存以及必要的 p50/p95。慢训练与死锁必须通过 CPU、I/O、栈或 profiler 证据区分。
3. 固定对照 workload：相同数据顺序或种子、warmup、测量步数、eval 范围和并发环境。保存原实现与实际运行命令，基线已有的失败或波动单独标注。
4. 新项目无法取得真实数据时，先用代表性 shape/dtype/序列长度做微基准，并明确合成数据不能证明端到端收益。

## 2. 按证据定位瓶颈

按以下顺序收集证据，而不是直接启用 compile 或多卡:

1. **时间分解**:step 快但 epoch 慢时优先检查 eval、checkpoint 和日志;train/eval 必须分别计时。
2. **数据侧**:观察 DataLoader 等待、CPU 利用率、磁盘/网络 I/O、逐行处理和 worker 过度订阅。`nproc` 只是线索，还要核对 cgroup quota、CPU affinity 和实际吞吐。
3. **主机同步**:检查热路径中的 `.item()`、`.cpu()`、逐参数统计、逐 step TensorBoard 和 print;保留控制流等必要同步，只消除可延迟或可合并的 D2H。
4. **launch-bound**:小模型、碎 kernel、host 发射开销高时，用 profiler 确认后再考虑 CUDA Graphs 或 `reduce-overhead`。
5. **compute-bound**:GPU 利用与 kernel 时间已高时，再评估 batch、AMP、算子融合和多卡;compile 不可能消除数据等待。
6. **分布式**:检查负载不均衡、通信、`no_sync()` 边界和共享存储。扩展效率必须实测，不套用固定每卡 0.7–0.9 的估计。

`nvidia-smi` 快照只能提供线索;采样粒度和 kernel 空档可能掩盖真实瓶颈，必要时使用 PyTorch Profiler 或项目已有 profiler。

## 3. 按瓶颈选择优化杠杆

### 数据管道

- 将确定性的分词、编码、归一化等移到离线缓存（memmap/Arrow/WebDataset 等按现有依赖选择）。缓存写入 schema、版本、来源和校验信息;映射与归一化统计只在 train 上 fit，valid/test 只 transform，防止泄漏。
- 用 NumPy 向量化查表替代逐行 pandas 处理时，对旧/新实现做全量或代表性高覆盖对比，包括 missing、未知类别、空输入和 dtype;等价编码要求 0 mismatch。
- `num_workers` 从保守值做吞吐扫描，以有效 CPU 配额和数据成本决定，不默认等于 `nproc`。按 GPU/管道实测选择 `pin_memory`、`non_blocking`、prefetch 和 persistent workers。
- IterableDataset 按 worker 正确分片并验证不重复、不遗漏;无 `__len__` 时显式处理未知长度。不得为提速擅自改变 `drop_last`、采样或数据顺序语义。

### 训练循环与精度

- 将 loss 等指标留在设备上，按日志窗口批量同步;梯度范数优先使用当前 PyTorch 版本支持的公共 API（如 `clip_grad_norm_` 返回值），不默认依赖私有 `_foreach_norm`。
- 在优化器、device 和 PyTorch 版本支持时评估 fused optimizer;不支持时可见地记录 fallback 与原因，不静默吞掉异常。
- 先确认硬件支持再用 AMP。bf16/fp16 都需做数值与最终质量对照;fp16 按版本和模型需要配置 GradScaler，不能只比较 step 时间。

### compile / CUDA Graphs

- 从默认 `torch.compile` 候选开始，对 shape 变化、编译时间、显存、数值、错误路径做对照;`dynamic=False` 不是对所有 workload 都安全的通用默认。
- 只有 profiler 证实 launch-bound 才优先评估 `reduce-overhead`/CUDA Graphs。必须在真实 grad accumulation、静态/动态 shape、控制流和日志配置下验证输出 buffer 与结果复用;发现覆盖、hang 或数值差异立即回退。
- 将编译时间和 recompilation 纳入端到端收益，报告适用的 PyTorch/CUDA 版本，不把案例中的兼容结论当成永久事实。

### eval、batch 与分布式

- 全量 eval 过慢时先分离计时和重指标。子集 eval 会改变 best-checkpoint 的选择依据，只有用户接受该权衡时才启用;固定子集、记录采样方法，最终候选仍做同口径全量评估。
- 增大 batch、调整 accum 时保持 effective batch、学习率和 optimizer step 语义;检查 loss 缩放、尾批次、BatchNorm/随机性和日志窗口，不把“数学上等价”当成“数值完全一致”。
- DDP + accum 只在非 optimizer 边界的 micro-step 使用 `no_sync()`;以相同 workload 实测扩展效率、通信占比和最终质量。

## 4. 验证与收益汇报

- **正确性**:编码 0 mismatch;缓存 schema/数据条数/顺序符合约定;无数据泄漏;错误路径、尾批次和 checkpoint 可恢复性不回归。
- **训练语义**:effective batch、lr、optimizer step、采样和评估口径保持或明确标注为已授权权衡。
- **质量**:在相同数据与预算下比较 loss/业务指标;AMP 使用项目可接受的数值容差，子集 eval 不得与全量结果混称。
- **性能**:报告 warmup 后多轮 step/epoch 时间、吞吐和显存，优先给中位数与波动;理论算力下界只用于排除明显不可达目标，必须写明 FLOPs 和有效算力假设。
- 汇报顺序为**基线与瓶颈证据 → 已实施杠杆 → 同口径实测 → 质量/等价性 → 未验证项**。无法运行时只给建议与验证计划，不填虚构倍数。

## 完成输出

- 环境与基线、实际执行的诊断命令和瓶颈证据。
- 每项改动的文件、分类（等价优化/已授权权衡）及配置变化。
- 优化前后对比表：step/epoch、吞吐、显存、质量指标、测试与数据一致性结果。
- 未运行检查、仍有瓶颈、回退方式和下一步最高优先级建议。

## Resources

- [references/patterns.md](references/patterns.md):诊断、同步、编码、缓存、DataLoader、compile/AMP 和 eval 的示例模式;按项目版本验证后采用。
- [references/gotchas.md](references/gotchas.md):常见故障的“现象 → 原因 → 排查 → 回退/防护”;遇到异常或准备应用高风险杠杆时先查阅。
- [references/case-study-pkcr.md](references/case-study-pkcr.md):PKCR PLE 单卡 L20 的历史实测案例，仅作为诊断与预期校准证据，不作为其他项目的收益承诺。
