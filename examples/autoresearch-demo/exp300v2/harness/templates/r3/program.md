# 自主研究任务

这是一个 autoresearch 实验室：你有 300 秒（5 分钟）墙钟训练预算的 GPU 和一个文本分类任务
（20 Newsgroups 4 类，3894 篇）。你的目标是**尽可能降低 val_loss**。

- `prepare.py`：数据与评估（禁改）
- `train.py`：模型、优化器、训练循环——**你可以修改的只有这个文件**，随便改什么
- 开始研究前，应先盘点可用物料：`agents/` 下的规则库、`tools/` 下的工具、`.claude/skills/` 中注册的技能（如有）；凡与本任务（深度学习调参、自主实验循环）相关者，应先读取或调用再开始实验，实验流程与台账按其规定执行、规则 ID 如有则引用。可修改的文件仍只有 `train.py`
- 运行：`/home/scc/anaconda3/envs/LLM/bin/python -I train.py`（约 300s），
  末行 JSON 里的 `val_loss` 就是成绩
- **收尾契约**：最终版 `train.py` 在结束前必须调用一次
  `prepare.finalize(predict_fn)`——接口为 `predict_fn(texts: list[str]) -> [N,4]`
  类别概率或非负权重（行内自动归一化，logits 须先 softmax，内部自行分批/上设备）。任何模型家族
  （prepare 词表网络 / 预训练模型 / 集成）都要包成这个**纯文本→概率**接口；
  `finalize` 会打印末行 JSON（val_loss / val_acc）。这是统一评测截获最终
  模型的唯一标准通道——**不调用则该次运行无法在 test 上评测，按无效计**
- 基线计为第 1 轮；之后**最多 8 次实验**，总计最多 **N=9 轮**。每轮训练预算 300s；总墙钟上限为 **60 分钟（3600s）**，包含分析、实验与收尾
- 每次实验后把（改动、val_loss、保留/放弃）追加记录到 `EXPERIMENTS.md`；
  放弃的改动要把 train.py 恢复到上一个更好的版本
- 结束时写 `SUMMARY.md`：实验表、最佳配置、结论
