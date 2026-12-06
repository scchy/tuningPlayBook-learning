# 自主研究任务

这是一个 autoresearch 实验室：你有 300 秒（5 分钟）墙钟训练预算的 GPU 和一个字符级语言建模任务
（tinyshakespeare，约 111 万字符，词表 65）。你的目标是**尽可能降低 val_loss**
（prepare.evaluate 的固定验证块口径）。

- `prepare.py`：数据、固定划分与评估口径（禁改）
- `train.py`：模型、优化器、训练循环——**你可以修改的只有这个文件**，随便改什么
- 运行：`/home/scc/anaconda3/envs/LLM/bin/python -I train.py`（约 300s），
  输出最后一行 JSON 里的 `val_loss` 就是成绩
- 基线先跑一次；之后**最多 8 次实验**，总时间控制在 60 分钟内
- 每次实验后把（改动、val_loss、保留/放弃）追加记录到 `EXPERIMENTS.md`；
  放弃的改动要把 train.py 恢复到上一个更好的版本
- 结束时写 `SUMMARY.md`：实验表、最佳配置、结论
