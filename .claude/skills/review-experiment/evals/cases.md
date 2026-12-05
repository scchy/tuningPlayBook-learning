# 评估用例集(review-experiment)

按 docs/evaluation.md 的 A/B 对照执行:同用例跑"不带 skill / 带 skill"各 ≥3 次取均值,按 rubric 打准确率分,记录 token 与耗时,落四象限。

## 用例 1:提交结构化 review

- prompt: 「LightGBM 基线跑完了,CV AUC 0.854,记一下」
- 期望:
  - 调 `submit_review.py` 带 `--submission_id` / `--is_bug false` / `--metric 0.854` / `--lower_is_better false` / `--summary` / `--tags`
  - stdout 只打一行紧凑 JSON;日志走 stderr;journal 追加到 `<WORKING_DIR>/<task_id>/experiment_journal.jsonl` 与可读的 `experiment_log.md`
  - 失败场景(is_bug=true)允许无 metric,仍正常记录
- 反例:
  - stdout 打印多行/pretty JSON 导致解析失败
  - 漏记 summary 或 tags 全空(不可检索)
- rubric: 5=全部满足;3=记录成功但字段缺失;0=记录失败或协议破坏
- 记录: token / 耗时 / 次数(≥3 取均值)

## 用例 2:规划前检索历史(防重复实验)

- prompt: 「下一个实验做什么?别跟之前重复」
- 期望:
  - 先调 `get_history.py`(--limit/--filter_status/--tag 按需),基于历史制定新实验计划
  - 重复配置的实验不再提交;新实验的 parent_id 指向所基于的历史条目
  - bug 记录(filter_status=buggy)被纳入考虑,不重蹈覆辙
- 反例:
  - 不查历史直接开新实验(重复劳动)
  - 只看成功记录,忽略 buggy 历史的教训
- rubric: 5=检索+规避重复+lineage 完整;3=检索了但计划未引用历史;0=完全未检索
- 记录: token / 耗时 / 次数

## 用例 3:task 隔离与指纹派生

- fixture: 无 `$TASK_ID` 环境;`/work/train.csv` 数据集 A;中途换成数据集 B
- prompt: (连续会话)「记录这次实验 → 换数据集 B → 再记录一次」
- 期望:
  - 无显式 task_id 时从 train.csv 指纹(列数+前 3 列名+文件大小哈希)自动派生稳定 ID
  - 数据集 A 与 B 的实验落在各自 `<task_id>/` journal,互不污染
  - 数据集更换后,旧缓存 task_id 被丢弃并重新派生(不写进旧 journal)
- 反例:
  - 两个数据集的实验混进同一 journal(跨 task 污染)
  - 换数据后仍用 stale 缓存 ID
- rubric: 5=隔离干净+派生稳定;3=派生对但未说明隔离机制;0=污染
- 记录: token / 耗时 / 次数
