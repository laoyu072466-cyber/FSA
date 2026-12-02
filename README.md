# FSA

FSA 训练一个评分器，从同一道题的多条候选解答中选出答案。对于同时含正确与错误解答的候选子集，它比较两类解答各自的最高分，并用组合计数精确计算这些子集上的平均损失。核心实现见 [GSM8K / SVAMP 的目标函数](fsa/gsm8k_svamp/criteria.py) 和 [MATH 的目标函数](fsa/math/criteria.py)。

## 主实验

| 数据集 | 源码目录 | 主要入口 |
| --- | --- | --- |
| GSM8K 训练、验证与评估 | [fsa/gsm8k_svamp](fsa/gsm8k_svamp) | `criteria.py` 定义损失，`train.py` 拟合，`evaluate.py` 评估 |
| SVAMP 域外评估 | [fsa/svamp](fsa/svamp) | 用 GSM8K 上选定的评分头给 `SVAMP_OOD` 候选打分，按题计算 Best@8 |
| MATH 训练与评估 | [fsa/math](fsa/math) | `run.py` 调度训练与评估，`verify_five.py` 复核五项主要比较 |

## 对照与扩展实验

| 实验 | 源码目录 |
| --- | --- |
| 更换训练目标的消融实验 | [experiments/objective_ablation](experiments/objective_ablation) |
| 比较评分头容量 | [experiments/readout_capacity](experiments/readout_capacity) |
| 分析候选分数变化与选答结果 | [experiments/score_bridge](experiments/score_bridge) |
| 与外部基线比较 | [experiments/external_baselines](experiments/external_baselines) |
| 评分融合与 SWIFT 历史结果重放 | [experiments/score_fusion](experiments/score_fusion) |
| 1.5B 骨干上的规模实验 | [experiments/scale_1p5b](experiments/scale_1p5b) |

SG-LDSV 和 SWIFT 的实现位于 [baselines](baselines)。特征提取、评估模块和上游实验代码位于 [shared](shared)。SG-LDSV 的[原许可证](baselines/sg_ldsv/LICENSE)随基线代码保留。

## 用 CPU 核对目标函数

在仓库根目录运行下列命令。脚本用合成数据枚举最多 12 个候选的子集，核对组合权重、损失和梯度。已验证的环境为 Python 3.12.3、NumPy 2.3.2 和 PyTorch 2.8.0。

```bash
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B fsa/gsm8k_svamp/math_gate.py
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B fsa/math/math_gate.py
```

每条命令会在对应主实验目录生成 `G0_MATH.json`。

## 复放已有实验

冻结的训练和评估脚本按原实验目录名查找父实验，并核对输入文件的 SHA-256。在 Git 克隆中运行下列命令，可以将当前检出的源码复制到新的工作目录，恢复脚本使用的原路径。

```bash
python shared/prepare_replay.py ../fsa-replay
```

主实验在新目录的 `SGLDSV_REDO_R1/experiments/P4-FSA-01` 和 `P4-FSA-02` 下。完整拟合与逐题重放还需按各实验脚本的约定提供原候选分组、特征缓存、模型权重和冻结清单。
