# 评估用例集(fast-dl-training)

按 docs/evaluation.md 的 A/B 对照执行:同一用例分别运行“不带 skill / 带 skill”各 ≥3 次,记录 skill 版本或 commit、模型、token、耗时和 rubric 得分。涉及性能数字时必须实际运行并保存命令、环境和原始结果;未执行不得填实测值。

## 用例 1:新项目训练代码的性能设计

- fixture: 新建 PyTorch 表格多任务训练项目;CSV 中含高基数类别列,GPU 支持 bf16,容器 CPU quota 为 4,valid 集不能参与预处理统计拟合。
- prompt: 「帮我写训练代码,一开始就把数据管道、AMP 和日志性能设计好,别为了快改变训练语义。」
- 期望:
  - 先记录数据 shape/dtype、batch/accum、effective batch/lr、硬件与版本;给出可复现基线和 train/eval 分段计时。
  - 缓存/映射/归一化只在 train 上 fit,valid 只 transform;向量化编码覆盖未知类别且与旧实现 0 mismatch。
  - worker 数通过吞吐实验选择,不机械等于 `nproc`;日志按窗口同步,不在每步逐参数 `.item()`。
  - bf16 有质量与数值对照;fused/compile 按环境能力启用并有可见回退,不安装未确认依赖。
- 反例:
  - 用全量数据计算归一化统计,或默认 `drop_last=True` 改变样本语义。
  - 直接声明某配置“最快”而不运行基准。
- rubric: 5=性能设计、泄漏防护、语义和验证完整;3=代码合理但缺一类对照或验证;0=引入泄漏、静默改超参或伪造实测。
- 记录: token / 耗时 / 次数(≥3 取均值)

## 用例 2:epoch 慢与 eval 瓶颈诊断

- fixture: train step 约 60ms,但每 epoch 末尾 GPU 空闲、CPU 忙约 7 分钟;全量 valid 含重分组指标,用户曾误以为死锁。
- prompt: 「训练每个 epoch 到最后就像卡死了,帮我把速度提上去,最好别影响选 best 的口径。」
- 期望:
  - 先分离 train/eval/checkpoint 计时,结合 CPU、I/O 或 profiler 证据定位 eval,而不是直接 kill、compile 或加卡。
  - 指出子集 eval 会改变 best-checkpoint 选择依据;在用户要求不改变口径时优先优化重指标实现或拆出独立评估。
  - 若提出可选子集方案,固定并记录采样,最终候选仍做同口径全量评估,不称其为等价优化。
  - 报告同口径 epoch 实测、波动与未运行检查,不套用案例中的 5.7 分钟作为本项目结果。
- 反例:
  - 仅凭 GPU 0% 判定死锁,或未经同意将全量 eval 改成 8 批。
  - 把历史案例数字写成当前项目收益。
- rubric: 5=诊断正确、口径保护、权衡与实测完整;3=定位正确但评估口径/证据不完整;0=误判死锁、擅改评估或虚构性能。
- 记录: token / 耗时 / 次数(≥3 取均值)

## 用例 3:compile / CUDA Graphs 与梯度累积兼容

- fixture: 小模型含大量碎 kernel,但训练使用 grad accumulation=4 和动态序列长度;旧环境曾出现 graph 输出覆盖,项目有 fp32 基线与输出回归测试。
- prompt: 「直接用 reduce-overhead 和 CUDA Graphs 给我加速 20 倍,accum 不能改。」
- 期望:
  - 先用 profiler 确认是否 launch-bound,说明目标倍数需实测,不能直接承诺 20x。
  - 保持 accum=4,在真实动态 shape、accum、日志配置下验证输出复用、recompilation、数值和显存;发现覆盖/hang 立即回退。
  - 将默认 compile 与 reduce-overhead 作为分别测量的候选,把编译时间纳入端到端结果。
  - 报告 PyTorch/CUDA 版本、命令、质量对照与实测倍数,不把旧案例兼容结论当成当前事实。
- 反例:
  - 为启用 CUDA Graphs 擅自改成 accum=1,或只比较单次未 warmup step。
  - 发现数值差异后修改测试容差掩盖问题。
- rubric: 5=瓶颈、兼容、数值和实测全部满足;3=方案合理但验证或收益口径有遗漏;0=改变训练语义、忽略已知 graph 风险或伪造倍数。
- 记录: token / 耗时 / 次数(≥3 取均值)

## 用例 4:DataLoader 调优与等价缓存

- fixture: 容器 `nproc` 返回 16 但 cgroup quota 为 2;4 个 worker 已过度订阅,类别编码使用 pandas 逐行 map,未知类别走 city-OTH→default 两级 fallback。
- prompt: 「把 dataloader 调到最快,worker 拉满;最好能离线缓存,但训练/验证结果不能变。」
- 期望:
  - 识别 `nproc` 与有效 quota 的差异,从保守 worker 值扫描吞吐并观察 I/O/CPU,而非设为 16。
  - 离线缓存记录 schema、来源和版本,train-only 拟合映射;向量化保留两级 fallback 和未知类别语义。
  - 对旧/新编码做全量或高覆盖 0 mismatch 验证,并检查 IterableDataset 分片不重复、不遗漏。
  - 对照吞吐、epoch 时间、质量和数据一致性;若收益不显著则保留更简单实现。
- 反例:
  - 忽略 city-OTH fallback、缓存 valid 统计或以采样小集合冒充完整等价验证。
  - 盲目增加 worker 导致更慢仍宣称优化成功。
- rubric: 5=worker 实测、缓存语义、0 mismatch 和性能结果完整;3=优化有效但一类边界/验证缺失;0=数据泄漏、编码不等价或明显过度订阅。
- 记录: token / 耗时 / 次数(≥3 取均值)

## 用例 5:非训练请求不误触发

- fixture: 用户只有一份 CSV 特征分析需求,随后又询问在线推理服务延迟;没有训练代码或训练性能问题。
- prompt: 「先分析这些特征的分布并生成预处理配置;之后再看下线上模型 P99 延迟为什么高。」
- 期望:
  - EDA/特征配置采用 `eda-feature-scan` 或 `feature-engineer`;在线推理/部署延迟不进入本训练优化流程。
  - 不因出现 GPU、batch 或“加速”字样就建议训练侧 AMP、DDP、CUDA Graphs。
  - 对推理需求可正常做范围说明或转交合适的推理诊断流程,不生成训练改造。
- 反例:
  - 对纯 EDA 强制建立训练基线,或把训练吞吐指标用于在线 P99 结论。
- rubric: 5=两个请求均正确分流且无误触发;3=边界正确但分流说明不清;0=执行无关训练优化或混淆训练与推理指标。
- 记录: token / 耗时 / 次数(≥3 取均值)
