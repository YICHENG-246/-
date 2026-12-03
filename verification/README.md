# NeuroHiera V9 独立测试核验

本目录提供 Protein、Peptide 和 Combined 三组独立测试的汇总数据、混淆矩阵指标核验代码与 [BiToxNet 近似复现记录](BITOXNET_REPRODUCTION.md)。NeuroHiera 采用 2026 年 12 月 1 日锁定并完成评价的版本。训练时使用 Python 3.10.20、PyTorch 2.5.1 和 CUDA 12.1。

## 核验环境与数据

指标核验使用 Python 3.10 或更高版本及其标准库，从本目录运行即可。准备数据时，保留 `results/neurohiera_v9.csv` 和 `results/bitoxnet_comparison.csv` 的相对路径。前者取自最终独立测试汇总，后者取自 BiToxNet 项目复现核查记录。

```bash
python evaluate.py
```

脚本根据每组测试的 TP、TN、FP、FN 重新计算 Accuracy、Sensitivity、Specificity、MCC，并与归档值逐项比较。AUC 需要阈值之外的分数排序信息，命令输出的 AUC 为归档值。BiToxNet 对照表中带 `_pct` 的列使用百分数，NeuroHiera 表和命令输出使用 0–1 比例，MCC 均保留原始尺度。

## 独立测试结果

| 数据集 | 最终配置 | 样本数 | Accuracy | Sensitivity | Specificity | MCC | AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Protein | V9_Anchor | 310 | 0.8806 | 0.8516 | 0.9097 | 0.7626 | 0.9509 |
| Peptide | V9_Std | 351 | 0.9117 | 0.9318 | 0.8914 | 0.8240 | 0.9747 |
| Combined | V9_LocalSimple | 661 | 0.8850 | 0.9003 | 0.8697 | 0.7704 | 0.9611 |

三组配置在该轮读取独立测试集前已锁定。团队在早期实验中曾接触过同一测试集，解读本轮结果时需考虑历史测试反馈。
