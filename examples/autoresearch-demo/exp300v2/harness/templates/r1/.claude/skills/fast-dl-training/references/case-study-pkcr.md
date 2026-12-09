# 实测案例：PKCR PLE 多任务模型（单卡 L20）——方法论的证据与预期校准

用途：解释该历史项目为何 100x 不可达、为何先检查数据侧;数字只适用于下述环境,不得作为其他项目的收益承诺。
项目：内部 PKCR 多任务训练项目(路径与内部环境标识略);单卡 L20,**nproc=3**,32GB。
以下代码行号是 2026-11-19 的历史快照,仅用于追溯该次实验。

## 基线与上限

- eager + 普通 Adam + batch5120：**~61ms/step**。最大隐藏瓶颈 = 每步对 ~300 参数逐个 `.norm().item()`（数百次 D2H 同步）。
- L20 算力下界 3–5ms/step → 单卡理论上限 **12–20x，100x 不可达**；4 卡 DDP 墙钟 **3–3.5x**。
- 数据侧瓶颈期：GPU util 仅 **19–21%**、显存 ~1GB、CPU 打满（4 worker > nproc3 过度订阅）→ parquet 读取+编码是主成本。

## 各杠杆落地与效果

| 杠杆 | 落地 | 代码位置 |
|---|---|---|
| 去 D2H 同步 | `torch._foreach_norm` 一次算梯度范数；gate/tower 统计仅 log_every(200) 步 | trainer.py:472-476, 482-502 |
| 大 batch 等价 | 5120×accum2 → 10240×accum1，effective batch/lr 不变 | base_pkcr_0901_1018_v2_new2.yaml:290-301 |
| worker 匹配 nproc | 4→2 | 同 yaml:291 |
| 编码去 pandas | searchsorted 向量化 + h3 city-OTH fallback 向量化，0 mismatch 验证 | dataset.py:100-152, 208-253 |
| compile/fused | mode=default + fused Adam（TypeError 回退） | trainer.py:817-832 |
| 子集 eval | `--max-eval-batches 8` 仅选 best-checkpoint，全量评估独立跑 | main.py:30-31 |
| 预编码缓存① | **收益最大但用户明确不做**——剩余上限受数据侧成本封顶 | — |

## eval 隐藏瓶颈与误判死锁教训

- 全量 valid 分段 GAUC（~47万样本）7+min，比 train 还慢，曾把 epoch 拖到 ~13min，被误判"卡死"。
- 判据：epoch 边界 tqdm 空白 + GPU 0% 时看主进程 CPU%——本案例中 **~106–110% 表明在算 eval**;~0% 也仍需结合栈、锁和 I/O 证据,不能单独判定死锁。勿据此直接 kill/回退。
- 加 `--max-eval-batches 8` 后 epoch 回 **~343–356s（≈5.7–5.9min）**：18ep≈1.7h、24ep≈2.3h。

## 坑位（通用教训的来源）

- 本历史环境中观察到 `torch.compile(mode="reduce-overhead")` 与 accum>1 的输出 buffer 覆盖问题,kernel 5.4 有 hang 风险警告,因此该次实验回退到 default;其他版本仍须重新验证,不能外推为永久结论。
- IterableDataset 无 `__len__`：该次实验在 trainer.py:315-318 处理 `len(train_loader)` TypeError;通用实现应显式表达未知长度,不用宽泛异常吞没其他错误。
- fused Adam 老版本 torch 不支持：该次实验在 trainer.py:831-832 捕获 TypeError 回退普通 Adam;回退应可见记录,且不得吞掉无关异常。

## 数据 exposure 换算（sample_rate=0.2）

epoch train_samples≈1.07 亿 → 全量≈5.35 亿行；5ep≈1 遍、18ep≈3.6 遍、24ep≈4.8 遍。改采样率/epoch 时按"看了几遍数据"汇报。