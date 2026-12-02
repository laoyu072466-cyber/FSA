# FSA

本仓库收录 GSM8K、SVAMP 和 MATH 上的有限候选集重排实验。FSA 的训练目标对同时含有正确与错误答案的候选子集取期望。实现按两类候选的分数排序，用组合计数给每一对分数加权，从而精确计算子集中最高错误分与最高正确分的 softplus 损失。

## 实验入口

以下目录均位于 `SGLDSV_REDO_R1/experiments/`。

| 目录 | 内容 | 入口 |
| --- | --- | --- |
| `P4-FSA-01` | GSM8K 训练，GSM8K 与 SVAMP 评估 | `criteria.py` 定义损失，`train.py` 训练，`evaluate.py` 评估 |
| `P4-FSA-02` | MATH 训练与评估 | `run.py` 调度各阶段，`verify_five.py` 复核五项主要比较 |
| `P4-ABL-01`、`P4-CAP-01` | 目标函数消融与读出头容量对照 | `train85.py`、`run.py` |
| `P4-BRIDGE-01` | 比较候选分数变化与选答结果 | `run72.py` |
| `P4-EXT-01`、`P4-EXT-02` | 外部方法与分数融合对照，包括 SWIFT 的历史结果重放 | `run71.py`、`g2run.py`、`swift_wo06_replay.py` |
| `P4-SCALE-01` | 在 1.5B 骨干上检验规模变化 | `start93.py` |

共享模块按原实验目录组织。`SGLDSV_REDO_R1/r1code` 和 `SGLDSV_REDO/vfrm` 提供特征、读出与评估代码。`SG_LDSV_GITHUB_CLEAN/sg_ldsv` 提供关联基线实现，其许可证保存在同级 `LICENSE`。

## 用 CPU 核对目标函数

以下检查使用合成候选，枚举最多 12 个候选的子集，核对组合权重、损失与梯度。运行环境为 Python 3.12.3、NumPy 2.3.2 和 PyTorch 2.8.0。

```bash
cd SGLDSV_REDO_R1/experiments/P4-FSA-01
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B math_gate.py
```

检查结果写入当前目录的 `G0_MATH.json`。原始拟合与逐题重放还需按各实验脚本的目录约定提供候选分组、特征缓存、模型权重和冻结的输入清单。
