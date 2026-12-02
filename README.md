# FSA · 有限候选选择感知学习

给定一道数学题和多条候选解答，FSA 给每条解答打分，选出最高分的一条。本仓库提供评分头的训练与评估代码。主实验使用冻结的 Qwen2.5-Math-7B 候选表示，训练一个含 6,337 个参数的评分头。

## 三个数据集怎样使用

- **GSM8K** 用 1,701 道训练题拟合评分头，在 189 道验证题上选择训练轮次，再评估 GSM8K 测试集。[GSM8K 训练入口](fsa/gsm8k_svamp/train.py)
- **SVAMP** 直接使用 GSM8K 验证集选定的同一组评分头。883 道 SVAMP 题只用于检验评分器换到另一个数据集后的选答表现。[SVAMP 评估入口](fsa/svamp)
- **MATH** 在本域独立训练评分头，用 1,418 道训练题拟合、158 道验证题选轮，再评估 MATH 测试集。[MATH 训练与评估入口](fsa/math/run.py)

## 主结果与 Best@8 的含义

**Best@8 衡量评分器最终选对解答的比例。** 每道题使用预先固定的 50 组候选，每组从该题取 8 条。MATH 中不足 8 条的题用该题全部候选。若唯一最高分解答错误，该组得 0 分，即使组里有正确解答。若两条解答并列最高且一对一错，该组得 0.5 分。先对每题的 50 组取平均，再对各题等权平均，最后平均三个种子（42、123、456）的结果。

| 评估集与代码 | 测试题 / 候选解答 | Pair Best@8 | FSA Best@8 | FSA − Pair（百分点） | 差值的 95% 同时置信区间（百分点） |
| --- | ---: | ---: | ---: | ---: | ---: |
| [GSM8K](fsa/gsm8k_svamp) | 1,142 / 17,925 | 76.183% | **76.282%** | +0.099 | [−0.341, +0.523] |
| [SVAMP](fsa/svamp) | 883 / 13,941 | 71.265% | **73.425%** | +2.160 | [+1.433, +2.898] |
| [MATH](fsa/math) | 340 / 4,174 | 70.708% | **71.567%** | +0.859 | [−0.343, +2.071] |

Pair 用同一评分头学习题内正确解答与错误解答的成对排序。差值区间按原题做 10,000 次配对重抽，并对各主实验预先指定的多项比较作校正。SVAMP 上相对 Pair 的提升区间完全高于零，GSM8K 和 MATH 的区间均包含零。[SVAMP 的五个对照结果](fsa/svamp/README.md#与五个对照的结果)

## 评分头如何学习

每条候选解答用 64 个数表示，它们是 32 个通道在有效回答位置上的均值和标准差。用训练集统计量标准化后，经 `64 → 96 → 1` 的 ReLU 网络得到一个分数。[特征读取与评分头](fsa/gsm8k_svamp/common.py)

设一道题有 `n` 条候选，令 `K = min(8, n)`。在同时含有正确和错误解答的每个 `K` 元子集中，记最高正确分为 `s_pos`、最高错误分为 `s_neg`。这一组的损失是 `softplus(s_neg - s_pos)`。FSA 把正、负候选分别排序，用组合计数求出每对分数成为两类最高分的次数，从而精确算出所有混合子集上的平均损失。评估时，评分器直接选最高分候选。[损失函数实现](fsa/gsm8k_svamp/criteria.py#L50)

## 用 CPU 核对目标函数

以下命令已在 Linux x86_64 和 Python 3.12.3 的全新环境中验证。自检使用合成候选，只需 NumPy 和 PyTorch。[PyTorch 官方安装说明](https://pytorch.org/get-started/previous-versions/)

```bash
git clone https://github.com/laoyu072466-cyber/FSA.git
cd FSA
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.2
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu

export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B fsa/gsm8k_svamp/math_gate.py
python -B fsa/math/math_gate.py
```

两个脚本成功时都会打印 `MATH_PASS`，并在各自目录写入 `G0_MATH.json`，其中 `status` 为 `PASS`。每个脚本检查 728 种候选组合情形和 1,012 项梯度。下节说明如何核对真实数据上的 Best@8。

## 复放已有实验

公开仓库包含源码和实验配置。上表的绝对成绩来自原实验 `ABSOLUTE_METRICS.csv` 中 `source=equal` 的 `Best` 列。要独立核对 FSA 与各对照的差值和区间，需要原实验保存的候选分数、标签和主要比较表。在 Git 克隆的根目录执行下列命令，将源码复制到原脚本使用的目录结构。目标目录须尚未创建。

```bash
python shared/prepare_replay.py ../fsa-replay
```

在 `../fsa-replay/SGLDSV_REDO_R1/experiments/` 下，将以下文件放入对应实验目录。`RAW/`、`REVIEW_INPUT/` 和表中的 `.csv` 文件均与复核脚本同级。

| 实验目录 | `RAW/` 与 `REVIEW_INPUT/` 各自需要的文件 | 脚本同级所需表格 | 成功标记 |
| --- | --- | --- | --- |
| `P4-FSA-01`（GSM8K 和 SVAMP） | `GSM8K_FIXED.npz`、`SVAMP_OOD.npz` | `PRIMARY_SIM6.csv` | `PASS: 6/6` |
| `P4-FSA-02`（MATH） | `MATH_FIXED.npz` | `PRIMARY_SIM5.csv` | `PASS: 5/5` |

```bash
fsa_experiments=../fsa-replay/SGLDSV_REDO_R1/experiments
python -B "$fsa_experiments/P4-FSA-01/verify_six.py"
python -B "$fsa_experiments/P4-FSA-02/verify_five.py"
```

以上两个脚本从已保存的预测重建候选组，复核 FSA 与各对照的差值和区间。若要重新拟合评分头，还需按各实验的 `ASSETS.json` 准备冻结特征、候选分组、初始化权重和输入校验清单。原实验的缓存和模型权重需另行提供。

## 对照实验与共享实现

| 想查看的实验 | 源码 |
| --- | --- |
| 更换训练目标或评分头容量 | [目标函数消融](experiments/objective_ablation) · [评分头容量对照](experiments/readout_capacity) |
| 分析分数变化如何影响最终选答 | [分数与选答分析](experiments/score_bridge) |
| 比较外部基线和评分融合 | [外部基线评估](experiments/external_baselines) · [评分融合](experiments/score_fusion) · [SWIFT 历史分数重放](experiments/score_fusion/swift_wo06_replay.py) |
| 在 1.5B 骨干上重复实验 | [1.5B 规模实验](experiments/scale_1p5b) |

基线代码包括 [SG-LDSV](baselines/sg_ldsv) 和 [SWIFT L28](baselines/swift_l28)。特征提取与评估模块位于 [shared](shared)。SG-LDSV 的授权条款见其[原许可证](baselines/sg_ldsv/LICENSE)。
