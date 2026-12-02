# SVAMP 域外评估

本实验在 GSM8K 上训练评分头并用 GSM8K 验证集选定权重，再在 `SVAMP_OOD` 的 883 道题、13,941 条候选解答上评估跨数据集表现。[数据划分与候选数量](../gsm8k_svamp/common.py#L13-L14)

| 阶段 | 在 SVAMP 上做什么 | 共享源码 |
| --- | --- | --- |
| 候选打分 | 用选定的权重为每条候选解答打分。 | [predict.py](../gsm8k_svamp/predict.py) |
| 汇总指标 | 按固定的八选一候选组计算 Best@8，按原题重抽估计区间。 | [evaluate.py](../gsm8k_svamp/evaluate.py) |
| 独立复核 | 从已保存的分数和标签重建候选组，复算 SVAMP 上 FSA 对五个对照的差值和区间。 | [verify_six.py](../gsm8k_svamp/verify_six.py) |

本目录的三个 `.py` 入口链接到 GSM8K 和 SVAMP 共用的原脚本。脚本会处理两个评估池，SVAMP 对应的输出标记为 `SVAMP_OOD`。使用原实验数据重放时，可按[仓库复现说明](../../README.md#复放已有实验)恢复脚本所用的目录。
