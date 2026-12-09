# PyTorch 高性能训练模式(按项目验证后采用)

以下示例用于说明实现方式,不是无需测量的默认配置。先确认 PyTorch/CUDA 版本、设备、数据语义和项目依赖,再做同口径基准与正确性对照。

## 1. 诊断命令与证据

```bash
nproc                                   # CPU 可用核数线索;仍需核对 cgroup quota / CPU affinity
nvidia-smi                              # 瞬时利用率与显存线索,不能单独判定瓶颈
ps -o pid,pcpu,etime,cmd -p <PID>       # 主进程 CPU 与运行时长
# 在训练循环中分别统计 data wait / train / optimizer / eval / checkpoint 时间
```

| 证据组合 | 候选瓶颈 | 下一步确认 |
|---|---|---|
| GPU 有空档、CPU/I/O 忙、DataLoader 等待长 | 数据侧 | 编码 profile、worker 扫描、磁盘/网络吞吐 |
| GPU 有空档、host 发射 kernel 开销高、kernel 碎 | launch-bound | PyTorch Profiler、compile/CUDA Graphs 小规模对照 |
| kernel 计算时间长、GPU 利用持续高 | compute-bound | AMP/batch/算子 profile,不先做数据重写 |
| step 稳定但 epoch 末尾耗时很长 | eval/checkpoint | 分段计时、指标计算与写盘 profile |
| 热路径存在多个 `.item()`/逐参数统计 | D2H 同步 | 合并或延迟同步后的 step 对照 |

低 CPU 与低 GPU 也不足以单独判定死锁;结合栈、锁和 I/O 等待证据,不主动 kill 用户进程。

## 2. 减少训练热路径同步

```python
log_every = 200
loss_window = torch.zeros((), device=device)
for step, batch in enumerate(loader):
    # forward / backward;grad accumulation 时按 accum 缩放 loss
    loss_window += loss.detach()
    if (step + 1) % grad_accum == 0:
        # 使用公共 API;返回的总范数可留在设备上,仅在日志步读取
        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    if (step + 1) % log_every == 0:
        avg_loss = (loss_window / log_every).item()  # 完整日志窗口只做一次同步
        print(f"step {step + 1} loss {avg_loss:.4f}")
        loss_window.zero_()
```

需要记录梯度范数时,在 optimizer 边界保存 detached 张量,并在与日志窗口对齐时读取;避免引用尚未赋值的 `total_norm`。不默认调用私有 `torch._foreach_norm`,不删除控制流所需同步。逐层/逐任务统计优先按日志窗口采样。

## 3. 向量化类别编码

```python
keys = np.array(sorted(mapping.keys()), dtype="U64")
vals = np.array([mapping[k] for k in keys], dtype=np.int64)

svals = np.asarray(values, dtype="U64")
idx = np.searchsorted(keys, svals)
idx_c = np.clip(idx, 0, len(keys) - 1)
hit = keys[idx_c] == svals
encoded = np.where(hit, vals[idx_c], default_id)
```

`mapping` 必须非空;未知类别和空输入要有明确语义。多级 fallback 逐级执行 hit/missing 检查。切换前对旧/新实现做全量或高覆盖逐列对比;等价编码要求 0 mismatch,并单独覆盖未知类别、空值和 dtype。

## 4. 离线预编码缓存

```python
cate = np.memmap("cate.i64", dtype=np.int64, mode="w+", shape=(N, C))
nume = np.memmap("nume.f32", dtype=np.float32, mode="w+", shape=(N, D))
# 训练时只做切片与 torch.from_numpy;实际格式按项目已有依赖选择
```

- 映射、词表和归一化统计只在 train 上 fit,valid/test 只 transform。
- 保存 schema、dtype、行数、顺序、来源指纹、代码/配置版本和校验信息;缓存不匹配时明确重建或失败,不静默混用。
- memmap、Arrow、WebDataset 都是候选,不为示例新增依赖。用户排除缓存时,只说明数据成本仍可能限制收益,不虚构剩余加速上限。

## 5. DataLoader 配置

```python
workers = 2  # 仅作扫描起点;根据有效 CPU quota、I/O 和端到端吞吐调整
loader = DataLoader(
    ds,
    batch_size=B,
    num_workers=workers,
    pin_memory=use_cuda,  # 与实际 H2D 管道一起测量
)
x = x.to(device, non_blocking=use_cuda and x.is_pinned())
```

`prefetch_factor` 只在 `num_workers > 0` 时设置;`persistent_workers` 需评估启动成本与驻留内存。不默认修改 `drop_last`、sampler 或数据顺序。IterableDataset 按 `worker_info.id/num_workers` 分片并验证不重复、不遗漏;无 `__len__` 时显式传递 `total_batches=None` 或等价状态,不用宽泛异常吞没其他错误。

## 6. compile / fused / AMP

```python
compiled_model = torch.compile(model)  # 候选实现,不代表所有 workload 都更快
with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
    loss = criterion(compiled_model(x), y)
```

- 分别测量 eager、默认 compile 和确有 launch-bound 证据时的 `reduce-overhead`;把编译/recompilation 纳入端到端时间。
- 在真实动态 shape、grad accumulation、控制流和日志配置下检查输出 buffer、显存、数值与错误路径;覆盖、hang 或质量回退时回到已验证实现。
- fused optimizer 先检查当前 PyTorch、optimizer 和 device 支持;回退普通实现时输出一次可见 warning 与原因,不捕获无关异常。
- bf16/fp16 都需质量对照;fp16 按模型和版本使用 GradScaler。数值敏感任务保留 fp32 参考。

## 7. eval 成本与 checkpoint 口径

```python
def evaluate(model, loader, max_batches=None):
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        # 保持 no_grad/inference_mode、模型模式和指标累积语义
```

`max_batches` 是改变 checkpoint 选择依据的**性能/质量权衡**,不是等价优化。只有用户接受时才启用;固定并记录子集采样,最终候选仍做同口径全量评估。若用户要求保持 best 口径,优先优化重指标实现或将评估独立运行。

## 8. batch / accum / DDP 语义

- batch 与 accum 调整时保持 effective batch、学习率、optimizer step 和 loss 缩放;尾批次、BatchNorm、随机性可能仍有数值差异,必须验证。
- 不依赖 `len(loader)` 判断 IterableDataset 的 accum 边界。
- DDP 非 optimizer 边界 micro-step 使用 `model.no_sync()`,边界步恢复通信;用相同 workload 实测扩展效率和通信占比,不套用固定多卡收益。

## 9. 上限估算与报告

```text
算力时间下界 ≈ 每 step 的有效 FLOPs / 可验证的设备有效 FLOPS
理论加速上限 ≈ 当前同口径 step 时间 / 算力时间下界
```

有效 FLOPs、反向倍数和设备有效算力都需写明来源与假设;不能使用固定“前向×3、利用率 0.3–0.6”替代分析。该估算只用于排除明显不可达目标,数据/I/O/eval 成本仍需单独计入。最终分别报告理论估计和实际多轮测量,不把两者混为一谈。
