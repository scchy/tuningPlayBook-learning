# Autoresearch 示例：一次完整调参循环的真实记录

这个目录是 [`agents/tuning-protocol.yaml`](../../agents/tuning-protocol.yaml) +
[`tools/quasi_random_search.py`](../../tools/quasi_random_search.py) 的**端到端实战**：
一个 agent 按协议四阶段（setup → experiment_design → analysis → adoption）调优一个
真实模型（sklearn digits + 纯 numpy MLP），全程留痕。

**先读 [`REPORT.md`](./REPORT.md)** —— 飞行记录仪：每轮的目标、设计、数字与规则引用。
亮点包括：AN-1 拦下贴边搜索空间、修复阶梯在 warmup 失败后由 clipping 命中、
以及最后 AD-1 拒绝发布两个「单次涨点、复测是噪声」的配置。

## 一键复现

```bash
bash examples/autoresearch-demo/rerun.sh   # 约 2~3 分钟，纯 CPU
```

依赖：numpy、scikit-learn、matplotlib（无深度学习框架、无 GPU）。

## 目录结构

| 路径 | 内容 |
| --- | --- |
| `train.py` | 可训练 pipeline：JSON 配置 → 指标 + 逐评估曲线 + 梯度范数（支持 warmup/clip/两种优化器） |
| `run_study.py` | 批量执行 trials.jsonl 并自动出轴图/曲线图；多种子重复刻画 trial variance |
| `spaces/` | 搜索空间与各轮配置（JSON） |
| `trials/` | 采样器产出的试验配置（JSONL） |
| `results/` | 每次运行的汇总 JSON + 曲线 CSV + study 汇总表 |
| `plots/` | 超参数轴图、训练曲线、不稳定修复对比图 |
| `REPORT.md` | 全过程记录（含规则 ID 引用） |

## 给 agent 的提示

在 Claude Code 中装好本仓库的 `tuning-playbook` 技能后，可以直接说：

> 用 tuning-playbook 协议，像 examples/autoresearch-demo 那样对我的任务跑一轮调参循环

技能会加载协议规则库并按同样的四阶段执行。
