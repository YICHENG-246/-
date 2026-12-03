NeuroHiera V9 课程汇报留痕

本目录把 2026-12-01 已归档实验整理为论文对照、分类头消融和数据划分审计。模型沿用本轮归档中在测试前锁定的版本。Protein 和 Combined 使用 V9_Anchor，Peptide 使用 V9_Std。项目此前接触过同一测试集，本次对比应作回顾性解读。

independent_test_comparison.csv 收录三个数据集的 V9 实测行与 BiToxNet Table 1 的全部方法，共 24 行。数据以 0 到 1 的比例保存，幻灯片上准确率、敏感度、特异度和 AUC 显示为百分比，MCC 保留原量纲。论文行没有填入 V9 的分类阈值。

paired_ablation_folds.csv 保留同一外层验证划分上的分类头对照。两组完整记录各五折，Combined 核验时只有两个可配对折。平均差值按折等权计算。Peptide 的分类头对照使用 V9_Anchor，独立测试使用 V9_Std。

split_similarity_audit.csv 保留已有同源性审计各阈值的命中数、分母和比例。各阈值计数相互包含。泛化审计反映数据划分中的相似性，具体残基和基序归因未建立。

evidence_verification.json 记录原始输入文件的 SHA-256 和核验结论。运行 python build_evidence.py 可从原目录中的归档重建表格。准确率、敏感度、特异度和 MCC 由混淆矩阵复算，AUC 由归档分数与标签复算。

PNG 对应汇报中的第 2、4、6、7 页。model_structure.png 是模型结构图，performance_gap.png 是性能差距图，split_similarity.png 是数据划分审计图，ablation_by_fold.png 是消融逐折图。

experiment_results.txt 汇总独立测试、分类头消融和误差诊断。bootstrap_metrics.csv 保留五项指标的 95% 区间，metrics_with_intervals.png 给出对照图。先运行 build_evidence.py，再用带 NumPy 和 Matplotlib 的 Python 运行 analyze_archived_results.py。重抽样固定种子 20261201。

论文来源 https://pmc.ncbi.nlm.nih.gov/articles/PMC13040786/#Tab1
