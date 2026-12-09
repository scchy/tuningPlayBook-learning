# fast-dl-training 常见陷阱

按“现象 → 原因 → 排查 → 回退/防护”使用本清单。这里记录容易误判或破坏训练语义的坑;实现示例见 `patterns.md`,历史数字见 `case-study-pkcr.md`。

## 1. worker 越多,吞吐反而越低

- **现象**:CPU 打满、GPU 等待、step 波动变大,增加 worker 后吞吐下降。
- **原因与排查**:`nproc`/`os.cpu_count()` 可能不等于有效 cgroup quota;worker 过度订阅、共享存储争抢和预处理过重表现相似。核对 CPU affinity/quota,固定数据与 batch,从保守值扫描 worker 并记录吞吐。
- **回退/防护**:回到实测最佳而非理论最大值;`num_workers=0` 时不要配置 `prefetch_factor`,也不要靠 `drop_last` 掩盖数据问题。

## 2. 逐参数统计产生大量隐藏 D2H 同步

- **现象**:GPU 有空档,step 固定多出数十毫秒,参数越多越慢。
- **原因与排查**:热路径中的 `.item()`、`.cpu()`、逐参数 norm、逐 step TensorBoard/print 会强制等待或增加 host 开销。用 profiler 和分段计时确认,不只依赖 `nvidia-smi`。
- **回退/防护**:指标留在设备上,按完整日志窗口批量同步;梯度范数使用当前版本公共 API。保留控制流需要的同步,不以“零同步”为目标删除必要逻辑。

## 3. 离线缓存提速后结果悄悄变化

- **现象**:读取更快,但类别映射、归一化、样本顺序或指标发生变化。
- **原因与排查**:缓存 schema/代码版本不一致,使用全量数据 fit 统计,或编码 fallback 与旧实现不同。核对来源指纹、dtype、行数、顺序、train-only 拟合范围和未知类别。
- **回退/防护**:缓存不匹配时明确重建或失败;等价编码做全量或高覆盖 0 mismatch,发现泄漏立即废弃缓存并从干净统计重建。

## 4. IterableDataset 多 worker 重复样本或长度误判

- **现象**:多 worker 后重复/遗漏样本,`len(loader)` 抛 TypeError,accum 或日志边界错位。
- **原因与排查**:每个 worker 读取了相同文件,或代码假定 MapDataset 长度可知。按 `worker_info.id/num_workers` 检查分片并统计样本指纹。
- **回退/防护**:显式表达未知长度和边界,不用宽泛 `try/except` 吞掉其他错误;验证所有 worker 合并不重不漏。

## 5. CUDA Graphs / reduce-overhead 输出覆盖或 hang

- **现象**:开启后结果复用、loss 异常、动态 shape 下频繁 recompile,特定环境出现 hang。
- **原因与排查**:graph buffer、静态输入假设、控制流或 grad accumulation 与当前实现不兼容。必须在真实 accum、shape、日志和 PyTorch/CUDA 版本下做输出与数值回归。
- **回退/防护**:发现覆盖、hang 或质量回退立即退回已验证的默认 compile/eager;不要为启用 graph 擅自把 accum 改成 1,也不把历史案例当成永久兼容结论。

## 6. fused optimizer 回退掩盖真实错误

- **现象**:配置写了 fused,实际长期运行普通 optimizer,性能假设失真。
- **原因与排查**:PyTorch 版本、optimizer 或 device 不支持;宽泛异常捕获还可能隐藏参数错误。
- **回退/防护**:先检查支持矩阵,回退时输出一次可见 warning 和原因;只处理已识别的不支持错误,其他异常保留上下文并失败。

## 7. 子集 eval 改变了 best-checkpoint 口径

- **现象**:epoch 明显变快,但 best 指标、checkpoint 排名或最终全量结果变化。
- **原因与排查**:子集分布、固定性和指标累积方式与全量不同;这不是等价优化。
- **回退/防护**:未经用户接受权衡不启用;启用时固定并记录子集,最终候选仍按同口径全量复核。若必须保持 best 口径,回退并优化重指标或拆分独立评估。

## 8. AMP 只比较速度,没有比较质量

- **现象**:step 变快,但出现 NaN、收敛变化或业务指标下降。
- **原因与排查**:硬件 dtype 支持、溢出、敏感算子和 GradScaler 配置不同。保留 fp32 参考,覆盖损失、关键输出和最终质量。
- **回退/防护**:按项目容差判断数值差异,异常时回退精度或缩小 autocast 范围;不得只通过调大测试容差掩盖回归。

## 9. batch/accum 数学等价被误当成数值等价

- **现象**:effective batch/lr 没变,但 loss 曲线、BatchNorm、尾批次或随机结果改变。
- **原因与排查**:optimizer step、loss 缩放、采样顺序、随机数和归一化统计仍可能不同。
- **回退/防护**:记录所有语义变化并做同数据/同预算对照;DDP + accum 只在非 optimizer 边界使用 `no_sync()`,扩展效率实测,不按线性或固定系数承诺。

## 10. 理论上限或单次计时被写成实测收益

- **现象**:未运行完整 workload 就声称“可提速 N 倍”,或只报告最快一次 step。
- **原因与排查**:理论 FLOPs 下界没有包含数据、I/O、eval 和编译成本;未 warmup、并发干扰和短测量会夸大收益。
- **回退/防护**:分别标注理论估计与实测;使用同口径、多轮、warmup 后的中位数和波动。无法运行时只给验证计划,不填性能数字。
