# V6与BiToxNet原文：相同原独立测试集评价

完成时间：2026-11-17T23:11:59+08:00

本报告比较原独立测试集上的五项指标。原文值来自Table 1，V6为本轮固定方案的实测值；没有使用CV值替代测试值。

除MCC外显示为百分数；差值为V6减原文，百分数指标差值单位为百分点，MCC为直接差值。

| 数据集 | 方法 | Accuracy (%) | Sensitivity (%) | Specificity (%) | MCC | AUC (%) |
|---|---|---:|---:|---:|---:|---:|
| Protein | BiToxNet原文 | 92.30 | 89.70 | 94.80 | 0.8460 | 98.20 |
| Protein | V6实测 | 88.39 | 89.03 | 87.74 | 0.7678 | 94.11 |
| Protein | 差值 | -3.91 | -0.67 | -7.06 | -0.0782 | -4.09 |
| Peptide | BiToxNet原文 | 96.00 | 94.90 | 97.10 | 0.9210 | 99.40 |
| Peptide | V6实测 | 87.46 | 85.80 | 89.14 | 0.7497 | 95.33 |
| Peptide | 差值 | -8.54 | -9.10 | -7.96 | -0.1713 | -4.07 |
| Combined | BiToxNet原文 | 92.70 | 94.60 | 90.90 | 0.8550 | 97.50 |
| Combined | V6实测 | 86.08 | 93.35 | 78.79 | 0.7293 | 94.55 |
| Combined | 差值 | -6.62 | -1.25 | -12.11 | -0.1257 | -2.95 |

## 模型与实验过程

- V6：残基属性早融合、多尺度卷积、11维生化统计条件注意力、分层Transformer；晚融合只用实际长度路由T与独立归一化的ESM均值M；无生化向量直接晚注入，无类型残差头。
- 按预登记方案，三个数据集各完成固定五折，最大100轮，验证AUC早停。没有追加种子或超参数搜索。
- 完整训练集重训均从头初始化，seed=42；训练轮数仅由对应五折最佳轮数的中位数确定。测试之前冻结所有结构、配置和训练轮数。
- 测试ESM使用与训练相同的冻结权重、float32、1000/750滑窗、重叠均值及特殊符号排除规则；Combined按自身行顺序复用同序列缓存。
- 描述符scaler仅在训练样本拟合，测试仅transform；全训练行数和均值/方差已重新核验。
- V6所有数据集阈值预先固定为严格p>0.50。原文Protein/Peptide/Combined分别为0.55/0.45/0.50；未使用测试调整阈值。
- 每个测试检查点均独立重建并复算预测与指标，未按测试表现挑选检查点。

| 数据集 | CV最佳轮次（五折） | 完整训练轮数 | 测试样本数 | 重载最大概率差 | 平均深度门控alpha |
|---|---|---:|---:|---:|---:|
| Protein | [8, 45, 15, 4, 10] | 10 | 310 | 1.110e-16 | 0.0851 |
| Peptide | [10, 24, 13, 20, 21] | 20 | 351 | 1.110e-16 | 0.0897 |
| Combined | [31, 8, 26, 9, 9] | 9 | 661 | 1.110e-16 | 0.0718 |

## 结论与边界

五项指标逐项是否高于论文报告值：

- Protein: {'accuracy': False, 'sensitivity': False, 'specificity': False, 'mcc': False, 'auc': False}
- Peptide: {'accuracy': False, 'sensitivity': False, 'specificity': False, 'mcc': False, 'auc': False}
- Combined: {'accuracy': False, 'sensitivity': False, 'specificity': False, 'mcc': False, 'auc': False}

单种子结果，尚无多种子稳定性或统计显著性证明；论文值经过四舍五入。Combined测试样本是Protein与Peptide测试样本的并集，不能视为三次独立外部验证。
前期BiToxNet复现曾使用这些测试数据，本项目已在初始协议中披露；本轮V6没有以测试指标选择结构、参数、阈值或检查点。V6设计曾参考训练集内部开发验证，因此CV结果属于开发评价。
测试集已用于本轮最终评价；之后若据此修改模型，需披露测试反馈，并用新的独立数据确认泛化。不能把后续修改继续宣称为本测试集完全未参与选择。

## 文件

- `artifacts/v6_final_plan.json`：正式实验前登记。
- `artifacts/v6_test_lock.json`：测试前冻结版本与训练轮数。
- `artifacts/v6_final_verification.json`：完整验收。
- `artifacts/v6_paper_independent_test_comparison.csv`：五项测试指标及差值。
- `runs/<Dataset>_V6_routed_seed42/`：五折权重、history、OOF和重载核验。
- `runs/final/V6_routed_seed42/<Dataset>/`：完整训练模型、scaler、测试逐条预测和指标。
- `artifacts/v6_final_learning_curves.png`、`artifacts/v6_final_test_roc.png`：训练轨迹与测试ROC。
- `artifacts/v6_final_source/`：源码和配置快照。

原文来源：本地`BiToxNet_Wang_et_al_2026_BMC_Biology.pdf`第4页Table 1、第13页阈值说明；DOI: https://doi.org/10.1186/s12915-026-02508-8 。
