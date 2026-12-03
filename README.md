# NeuroHiera：多肽与蛋白质神经毒性预测

## 最终 V9 实验

课程项目以 2026 年 12 月 1 日完成的 V9 独立测试为准。模型结构见 [v9_model.py](src/v9_model.py)，基础配置见 [v9_model.json](configs/v9_model.json)。[最终实验报告](docs/V9_SIMPLE_LOCAL_FINAL_REPORT.md) 记录了训练内选型、独立测试结果及其局限。[BiToxNet 近似复现记录](verification/BITOXNET_REPRODUCTION.md) 提供基线与论文 Table 1 的对照。

| 数据集 | 最终配置 | 训练样本数 | 独立测试样本数 | AUC | MCC |
| --- | --- | ---: | ---: | ---: | ---: |
| Protein | V9_Anchor | 1240 | 310 | 0.9509 | 0.7626 |
| Peptide | V9_Std | 1403 | 351 | 0.9747 | 0.8240 |
| Combined | V9_LocalSimple | 2643 | 661 | 0.9611 | 0.7704 |

### 实验环境与数据

最终实验环境为 Python 3.10.20、PyTorch 2.5.1、CUDA 12.1、NumPy 2.1.3、Pandas 2.2.3 和 scikit-learn 1.6.1。版本明细见 [环境记录](runs/final/V9_simplelocal_20261201/environment.json) 和 [依赖快照](artifacts/requirements.snapshot.txt)。

三个数据集沿用 BiToxNet 的原始训练集与独立测试集划分。[数据清单](artifacts/data_manifest.json) 记录了原文件和项目快照的对应关系、样本数及 SHA-256。三组 V9 配置在本轮独立测试前已锁定。团队此前曾接触过同一测试集，解读结果时需考虑历史测试反馈。

### 环境依赖与安装

Python 3.10+、PyTorch 2.5.1、CUDA 12.1、NumPy 2.1.3、Pandas 2.2.3、scikit-learn 1.6.1；完整包清单见 [依赖快照](artifacts/requirements.snapshot.txt)。

```text
pip install -r artifacts/requirements.snapshot.txt
```

### 数据准备

`data/raw/<Dataset>/train.csv` 与 `test.csv` 已随仓库提供，来源、样本数与 SHA-256 见 [数据清单](artifacts/data_manifest.json)。固定五折划分见 `artifacts/splits/<Dataset>_folds.csv`。需要重建检查时可运行：

```text
python scripts/prepare_data.py
python scripts/audit_data.py
```

V9 推理还需要 ESM2 `esm2_t30_150M_UR50D` 的逐残基特征；提取入口为 `scripts/extract_residue_embeddings.py`，缓存可由脚本重新生成，不随仓库分发。

### 训练与测试命令

三组最终配置为 Protein=V9_Anchor、Peptide=V9_Std、Combined=V9_LocalSimple。训练入口 `scripts/v9.py`（不加 `--fold` 时训练全部 5 个外层折）：

```text
python scripts/v9.py --dataset Protein  --model V9_Anchor     --train --run-dir runs/v9_nestedcv_V9_Anchor_Protein_20261201_retry1
python scripts/v9.py --dataset Peptide  --model V9_Std        --train --run-dir runs/v9_nestedcv_V9_Std_Peptide_20261201
python scripts/v9.py --dataset Combined --model V9_LocalSimple --train --run-dir runs/v9_nestedcv_V9_LocalSimple_Combined_20261201v2
```

最终独立测试评价入口 `scripts/v9_final_evaluation.py`。先用 `--lock-only` 在**不读取测试集**的前提下冻结选型，再用 `--use-existing-lock` 评价：

```text
python scripts/v9_final_evaluation.py ^
  --protein  artifacts/v9_simple_local_20261201v2/selection_Protein.json ^
  --peptide  artifacts/v9_simple_local_20261201v2/selection_Peptide.json ^
  --combined artifacts/v9_simple_local_20261201v2/selection_Combined.json ^
  --output runs/final/V9_simplelocal_20261201 --lock-only

python scripts/v9_final_evaluation.py ^
  --protein  artifacts/v9_simple_local_20261201v2/selection_Protein.json ^
  --peptide  artifacts/v9_simple_local_20261201v2/selection_Peptide.json ^
  --combined artifacts/v9_simple_local_20261201v2/selection_Combined.json ^
  --output runs/final/V9_simplelocal_20261201 --use-existing-lock
```

归档指标核验（仅依赖 Python 标准库，在仓库根目录运行）：

```text
python verification/evaluate.py
```

脚本从 [汇总表](verification/results/neurohiera_v9.csv) 读取混淆矩阵，复算 Accuracy、Sensitivity、Specificity 和 MCC；输出中的 AUC 来自归档值。

### 模型权重下载方式

三组最终 V9 权重（每组 25 个 checkpoint，合计约 43 MB）与自包含的加载/预测脚本位于 6.1 交付包 `提交准备/6.1_模型文件/`，按任务书分工通过百度网盘分发、不随本仓库上传：

- Protein（V9_Anchor）：【待填：百度网盘链接，有效期一年内】
- Peptide（V9_Std）：【待填：百度网盘链接，有效期一年内】
- Combined（V9_LocalSimple）：【待填：百度网盘链接，有效期一年内】

下载并解压后，按 `提交准备/6.1_模型文件/README.md` 的说明运行 `predict.py` 完成新序列预测。每组必须保留完整的 25 个 `model.pt` 以及 `ensemble.json`、`config.json`、`fold_i/calibration.json`，缺少任一文件都无法复现报告中的集成指标。

## 历史实验记录

以下各节保留 V9 消融及早期版本的环境和实验记录。涉及默认版本、训练进度和测试状态的描述均对应记录当时的阶段。

2026-12-01：V9 已完成训练内受控消融（Std 特征、长度特征、分类头深度、局部分支、FiLM、温度校准），未读取独立测试集。结论与逐折配对差值见 [V9 消融实验报告](docs/V9_ABLATION_REPORT.md)，汇总数据见 `artifacts/v9_ablation_20261201/`。

2026-12-01 晚：按“极简局部残差 + 可选两输入门控”方案完成分阶段优化。训练内结果显示局部残差仅在 Combined 稳定有效，门控被拒绝；锁定 Protein=V9_Anchor、Peptide=V9_Std、Combined=V9_LocalSimple 后完成一次独立测试，结果见 [V9 极简局部残差最终报告](docs/V9_SIMPLE_LOCAL_FINAL_REPORT.md) 与 `runs/final/V9_simplelocal_20261201/`。

2026-11-19：已新增依据 V6 诊断文档实现的 V7 `LeanResidualNeuroNet`，**尚未训练**。新入口 `scripts/v7.py` 默认只做预检查；详见 [V7 优化实施说明](docs/V7_IMPLEMENTATION_NO_TRAINING.md)。原 V4/V6 入口、配置与历史结果保留。以下内容包含之前阶段的历史说明，V7 的独立校准、阈值与集成协议以新说明为准。

已完成第1至6步工程实现，以及完整模型首次正式五折和两项单折探索性消融。当前默认模型为V4_full，日常开发入口仍默认单折短训练。首次正式结果与结论见 `docs/FULL_MODEL_CV_REPORT.md`；当前完整配置没有在三个数据集上超过均值基线，独立测试尚未在新模型上评价。

## 从这里开始

新项目目录为 `D:\2026研一大作业\高级人工智能大作业\NeuroHiera`。

继续使用已有解释器：

```text
D:\2026研一大作业\高级人工智能大作业\.envs\bitoxnet\python.exe
```

环境检查已确认 Python 3.10.20、PyTorch 2.5.1、CUDA 12.1，RTX 4060 Laptop GPU 可用。具体版本、权重哈希和合成数据前向/反向检查见 `artifacts/environment.json`。`requirements.snapshot.txt` 是当前安装清单，不要求重新安装或升级环境。

PyCharm 可将本目录打开为项目，并选择上述现有解释器。依次右键运行 `scripts/prepare_data.py`、`scripts/check_environment.py`、`scripts/audit_data.py`，均无需参数；脚本通过自身位置定位数据，不依赖运行目录。

## 本阶段已准备的内容

| 内容 | 位置 | 作用 |
| --- | --- | --- |
| 实验协议 | `configs/protocol.json` | 种子、五折、阈值、选型及测试规则 |
| 原始数据副本 | `data/raw/<Dataset>/train.csv`、`test.csv` | 六个与原文件字节一致的快照 |
| 数据来源清单 | `artifacts/data_manifest.json` | 原文件和副本路径、SHA256、行顺序、计数 |
| 固定折划分 | `artifacts/splits/<Dataset>_folds.csv` | 后续所有变体共用 |
| 数据检查报告 | `artifacts/data_audit.json` | 类别、长度、重合、合并关系、特征元数据核验 |
| 协议锁定记录 | `artifacts/protocol_lock.json` | 协议、清单、三套折划分的SHA256 |
| 环境快照 | `artifacts/environment.json` | 解释器、依赖、GPU和本地ESM2权重 |
| 五项指标 | `src/metrics.py` | 固定输入验证、概率AUC和混淆矩阵 |
| 数据接口 | `src/data.py` | 默认读取训练集、加载已锁定折划分 |
| 边界检查 | `tests/test_stage1.py` | 指标、行顺序、篡改拒绝、默认训练不打开测试文件 |
| 验收记录 | `artifacts/stage1_verification.json`、`stage1_tests.txt` | 自动检查结果及代码来源哈希 |
| 历史设计资料 | `docs/` | 规划文档副本；其中“尚未建立项目”的描述是历史状态 |

数据集副本与原始划分保持一致：

| 数据集 | 训练数 | 正/负类 | 测试数 | 正/负类 | 验证折大小 |
| --- | ---: | --- | ---: | --- | --- |
| Protein | 1240 | 620/620 | 310 | 155/155 | 248/248/248/248/248 |
| Peptide | 1403 | 701/702 | 351 | 176/175 | 281/281/281/280/280 |
| Combined | 2643 | 1321/1322 | 661 | 331/330 | 529/529/529/528/528 |

审计确认三个数据集内无重复序列，所有训练集序列与所有测试集序列之间无完全一致的序列。该检查只覆盖完全一致序列，没有重新进行同源性搜索，也没有改变官方测试集。Combined 是 Protein 与 Peptide 的合并，顺序不同，不能把三套测试结果当作三个独立外部数据源。

## 固定的实验规则

- `Label=1` 表示神经毒性，`Label=0` 表示非神经毒性。
- 固定划分种子42，分层五折；Combined 按“标签×序列类型”分层。类型边界为长度50。
- 折文件的 `row_index` 从0开始，`fold` 从1开始。某折验证行为 `fold == k`，训练行为其余行。
- 后续模型复用折文件，不因模型变化重新划分。输入和划分发生变化时接口会拒绝继续运行。
- scaler和特征选择只在每折训练部分拟合。验证数据只变换，独立测试不参与模型选择。
- 阈值预先固定为0.50，概率**严格大于**0.50才判正类。AUC使用连续概率。
- JSON保存小数指标；Accuracy/Sensitivity/Specificity/AUC为0到1，MCC为-1到1。展示时再转百分比。
- 默认训练和试运行不读取独立测试数据。当前审计读取测试CSV只用于完整性核验，没有计算测试性能。
- 早停和选型依据验证AUC；最终在完整训练集重训，轮数取各折最佳轮数中位数，不按测试选最佳折。
- 团队此前已经看过BiToxNet复现的测试结果，后续如实记录方法决策与正式测试次数。

## 命令行复查

以下命令均在工作区根目录 `D:\2026研一大作业\高级人工智能大作业` 的 PowerShell 中执行：

```powershell
& '.\.envs\bitoxnet\python.exe' 'NeuroHiera\scripts\prepare_data.py'
& '.\.envs\bitoxnet\python.exe' 'NeuroHiera\scripts\check_environment.py'
& '.\.envs\bitoxnet\python.exe' 'NeuroHiera\scripts\audit_data.py'
& '.\.envs\bitoxnet\python.exe' 'NeuroHiera\scripts\verify_stage1.py'
```

这些脚本均可重复运行。数据准备和审计若发现已有快照、折划分或协议内容变化，会报错而不静默覆盖；不要通过删除锁文件规避错误，应先定位差异。合法协议升级需要显式创建新的协议版本并保存旧实验来源。

在新项目目录内运行自动检查：

```powershell
Set-Location 'D:\2026研一大作业\高级人工智能大作业\NeuroHiera'
& '..\.envs\bitoxnet\python.exe' -m unittest discover -s tests -v
```

## 后续代码怎样读取数据与指标

从项目根目录或已经配置模块路径的脚本中：

```python
from src.data import load_split, load_folds, fold_indices
from src.metrics import binary_metrics

frame = load_split("Peptide")  # 默认只读train.csv
folds = load_folds("Peptide", frame)
train_idx, val_idx = fold_indices("Peptide", 1, frame)
# train_frame = frame.iloc[train_idx]
# val_frame = frame.iloc[val_idx]

example = binary_metrics([0, 0, 1, 1], [0.1, 0.8, 0.6, 0.9])
assert example["accuracy"] == 0.75
assert example["auc"] == 0.75
```

`binary_metrics` 返回五项指标、样本数、阈值以及TN/FP/FN/TP。输入必须是等长一维数组、0/1标签和有限的0到1概率；只有一个类别时AUC未定义，函数会明确报错。

## 第2步可复用的资源

现有训练ESM2特征不重复复制，通过 `artifacts/data_manifest.json` 的 `resources` 引用 `../BiToxNet/Derived/<Dataset>/esm_train.csv` 及元数据，并记录实际文件哈希。已检查各自形状为训练样本数×640，数值有限，元数据中的原始输入哈希与序列顺序一致。没有读取独立测试特征。

ESM2权重继续使用 `../.hf_cache/esm2_local/`，约150M参数，无需重新下载。

`640 → 128 → 64 → 1` 的MLP基线已实现，分别支持旧均值特征 `B0_cached_mean_mlp` 与统一逐残基缓存均值 `B0_residue_mean_mlp`。两个基线使用相同固定五折与训练设置；正式运行均保存权重、折内scaler、折外概率和重载验证。

第3步新增 `configs/embedding.json`、`src/features.py`、`scripts/extract_residue_embeddings.py`、`scripts/verify_stage3.py` 和 `tests/test_stage3.py`。完整逐残基缓存位于 `cache/esm2_fp32_w1000_s750_v1`，变长数据和mask接口在 `src/data.py`。

第4步 `V1_local` 已完成23项检查、三个数据集各五折训练和全部权重重载。结果见 `artifacts/stage4_verification.json` 与 `artifacts/stage4_cv_comparison.csv`。源码与配置快照在 `artifacts/stage4_source/`。

V1的Peptide准确率和MCC略升，AUC下降；Protein和Combined未超过均值MLP，因此保留基线及负结果。上述结果均为训练集OOF，未运行独立测试。

第5、6步已接通V2/V3/V4，新增432维序列描述符、分层注意力、均值旁路、门控融合和类型残差头。三个数据集各做一次第1折、3轮开发训练。当前验收报告为 `artifacts/full_framework_verification.json`，结果位于 `runs/development/`；这些结果不是正式五折或独立测试结果。

完整模型默认单折运行：`train.py --dataset ALL --model V4_full`。正式实验需显式加 `--fivefold`。不再逐模块运行五折。历史规划文档和工程验收记录反映各自阶段的状态，当前研究状态以本README和下述首次正式结果为准。

## 首次正式完整模型实验

已执行 `train.py --dataset ALL --model V4_full --fivefold`，三个数据集共15个折模型，全部重载与指标复算通过。正式结果在 `runs/<Dataset>_V4_full_seed42`。

主指标为平均折内验证AUC：Protein为90.14%（均值基线93.45%），Peptide为94.88%（基线95.06%），Combined为92.33%（基线94.36%）。同时保存汇总OOF的Accuracy、Sensitivity、Specificity、MCC、AUC，不混淆两种AUC汇总。

按 `configs/full_cv_plan.json`，只在Combined第1折额外训练了V3和V2，未重复每个模块的整套五折。V2的单折AUC高于V4，但准确率和MCC没有同步上升，不能据此认定有稳定增益。

关键输出：

- `docs/FULL_MODEL_CV_REPORT.md`：完整对照、边界和后续决策。
- `artifacts/full_cv_verification.json`：正式五折的重载与指标核验。
- `artifacts/full_cv_comparison.csv`：B0/V1/V4的三数据集五项指标及平均折AUC。
- `artifacts/full_cv_learning_curves.png`：训练损失与验证AUC。
- `artifacts/full_cv_probability_diagnostics.csv`：逐折概率尺度诊断。
- `artifacts/full_cv_error_transitions.csv`：完整模型与基线的错误变化。
- `artifacts/full_cv_ablation_verification.json`：两项单折消融验收。
- `artifacts/full_cv_single_fold_ablations.csv`：单折探索性结果。

当前结论是“工程流程可复现，性能改进假设未获支持”，并非已完成任务三的性能突破。下一轮应先在训练集内控制容量与正则化、检查理化分支及融合方式，选定方案并检查稳定性后再完整重训和评价原独立测试集。旧结果和负结果均保留。

第1步检查通过仅说明实验基础设施可用，不代表新模型已经训练或超过论文指标。

## V6融合修订（2026-11-17）

后续报告遵循用户指定的`docs/COMPARISON_POLICY.md`：性能比较以BiToxNet原论文Table 1为主要对照，B0只作内部辅助分析。明确区分开发验证与独立测试；原独立测试结果未产生时标为待评价，不以CV数值计算论文提升幅度。

最终论文对照仍是BiToxNet Table 1的原独立测试结果；B0是本项目内部开发参照，CV数值不直接与论文测试指标比较。

新增`V6_routed`：生化统计只条件化残基注意力，实际长度只生成晚融合门控，T与独立归一化的ESM均值M加权后进入共享分类头。移除描述符的直接晚注入及类型残差头，不保证等价于保留B0或改善泛化。旧V4默认入口和历史结果保留。

全42项检查通过，三个数据集各完成第1折3轮开发训练及重载验证；本轮未做正式五折或独立测试。使用现有环境，无需重建。设计、解释边界和下一步见`docs/ROUTED_FUSION_REVISION.md`，工程结果见`docs/ROUTED_REVISION_RESULTS.md`；验收在`artifacts/routed_revision_verification.json`。

新版入口：`train.py --dataset Protein --model V6_routed`，默认单折3轮；仅显式`--fivefold`才执行正式五折。后续先固定开发折训练到原定早停，分项验证结构贡献，再做候选的多种子检查与正式五折。

## V6正式训练与原独立测试（2026-11-17）

用户随后明确要求完成V6训练及原独立测试评价。本轮已完成三个数据集各五折、全部15个检查点复算，以及从头初始化的完整训练集重训。固定种子42，最终轮数仅取五折最佳轮次的中位数：Protein=10、Peptide=20、Combined=9。所有模型及预处理器在测试前冻结，再使用相同冻结ESM定义提取测试特征。

| 数据集 | 原文Accuracy (%) | V6测试Accuracy (%) | 原文AUC (%) | V6测试AUC (%) |
|---|---:|---:|---:|---:|
| Protein | 92.30 | 88.39 | 98.20 | 94.11 |
| Peptide | 96.00 | 87.46 | 99.40 | 95.33 |
| Combined | 92.70 | 86.08 | 97.50 | 94.55 |

V6在三个原独立测试集上的五项指标均低于原文报告值，尚未完成任务三的性能突破。完整五项对照及差值见`docs/V6_FINAL_TEST_REPORT.md`与`artifacts/v6_paper_independent_test_comparison.csv`。这一次是实际独立测试结果，不再用内部CV值替代。

V6阈值始终固定为严格p>0.50；原文Protein/Peptide/Combined阈值分别为0.55/0.45/0.50，报告中已说明。没有根据测试结果调参、调整阈值或挑选模型；本轮为固定单种子评价，未证明多种子稳定性。

共47项实现/协议检查通过，15个CV模型及3个最终测试模型重载核验通过；另用独立混淆计数与秩统计AUC复核保存的测试预测，核验均通过。这些是工程正确性结论，不代表性能提升。

最终权重、训练统计与逐条测试预测位于`runs/final/V6_routed_seed42/<Dataset>/`。测试前登记与冻结记录为`artifacts/v6_final_plan.json`、`artifacts/v6_test_lock.json`及`artifacts/v6_final_weights_lock.json`；完整验收在`artifacts/v6_final_verification.json`，独立输出复核在`artifacts/v6_final_output_audit.json`；源码快照在`artifacts/v6_final_source/`。

正式执行入口为`scripts/v6_final_evaluation.py --phase all --device cuda`（前提是V6三套正式五折已完成）。旧V6三轮开发报告仅反映此前阶段；当前状态以本节、最终报告和`artifacts/research_status.json`为准。测试已用于本轮最终评价；后续若参考这些结果修改模型，需披露测试反馈并另行确认泛化。

## B0追加原独立测试（2026-11-18）

按用户要求，对既有`B0_residue_mean_mlp`复核15个历史CV模型后，使用原参数、seed42、完整训练集从头重训（Protein=11轮、Peptide=6轮、Combined=11轮），再评价原测试集；没有重新搜索超参数、种子或阈值。

| 数据集 | 原文Accuracy (%) | B0测试Accuracy (%) | 原文AUC (%) | B0测试AUC (%) |
|---|---:|---:|---:|---:|
| Protein | 92.30 | 86.45 | 98.20 | 94.05 |
| Peptide | 96.00 | 91.45 | 99.40 | 96.74 |
| Combined | 92.70 | 88.05 | 97.50 | 95.06 |

B0五项指标仍全部低于原文。相对V6，B0在Peptide的五项指标均更好，在Combined上AUC、Accuracy、Specificity、MCC更好但Sensitivity更低；Protein则V6更好。单种子结果不能独立证明结构因果或统计显著性。

完整五项及原文、V6对照见`docs/B0_FINAL_TEST_REPORT.md`，数据在`artifacts/paper_b0_v6_independent_test_comparison.csv`；权重和逐条预测在`runs/final/B0_residue_mean_mlp_seed42/<Dataset>/`。验收在`artifacts/b0_final_verification.json`，独立复核在`artifacts/b0_final_output_audit.json`，源码快照在`artifacts/b0_final_source/`。执行入口为`scripts/b0_final_evaluation.py`。

下一轮建议与依据见`docs/B0_RESULTS_AND_NEXT_OPTIMIZATION.md`：先做均值归一化路径对照，再评估保留完整B0的小局部logit残差；有限训练内调参和少量多种子筛选后，只对最终方案统一五折。该候选尚未实现或训练。此次B0计划在已看到V6测试后登记，已在报告中披露；后续开发需继续避免测试选参，并对测试反馈及独立确认方式透明说明。
