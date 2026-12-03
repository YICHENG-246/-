# 原独立测试集确认

2026-11-17重新核对论文数据声明、作者GitHub仓库及本地文件。本轮只检查数据完整性，没有运行B0、V4、V6测试预测。

## 来源与一致性

论文明确将数据和代码公开于 https://github.com/Feng106-w/BiToxNet ，另列Zenodo归档 https://doi.org/10.5281/zenodo.17973979 。

本轮通过GitHub公开API获取main目录树，tree SHA为`4c27b89d2238fd783ed5fdd3fb1e2405f5eda186`，返回内容未截断。按Git blob算法计算本地测试CSV哈希，三个文件均与当前官方仓库对应条目完全一致；NeuroHiera副本又与本地官方来源文件、初始锁定manifest一致。

| 数据集 | 作者文件 | 样本数 | 正类 | 负类 |
|---|---|---:|---:|---:|
| Protein | Dataset/Protein/test.csv | 310 | 155 | 155 |
| Peptide | Dataset/Peptide/test.csv | 351 | 176 | 175 |
| Combined | Dataset/Combined/test.csv | 661 | 331 | 330 |

项目副本位于`data/raw/<Dataset>/test.csv`。这就是本项目按论文原独立测试要求保留的测试集，不是另外随机划分的测试集。`Dataset/External dataset.csv`是另外的外部不平衡评价数据，不应替换Table 1对应的三套测试集。Combined包含前两类测试样本，不应视为第三次独立外部重复验证。

## 权重状态

- 作者README的“pre-trained model”链接为ESM2 t30 150M UR50D编码器，不能据此声称已取得训练好的BiToxNet毒性分类器。
- 当前完整GitHub目录树未发现`.pt/.pth/.ckpt/.pkl/.joblib/.safetensors`文件。
- Zenodo本轮访问遇到证书主机名不匹配，未完成内容核验。因此不能断言作者所有渠道均未提供分类器权重。
- `BiToxNet/Runs/`中的本地模型是前期复现训练的产物，不能标记为作者原始发布权重；前期复现已有近似实现，相关限制在各阶段文档中。

## 正式比较方式

可冻结已完成CV的B0/V4历史方案，按预先确定的全训练集重训规则生成最终模型，在以上对应原测试集上报告五项指标，与原文Table 1计算差值。当前缺少的是这一步的最终模型及预测结果，并非测试数据。必须冻结并保存版本、预处理、训练轮数及阈值；不得通过测试结果反选折、调阈值或指导后续模型选择。多方案均应按预先登记的方案完整报告。

若另一研究没有公开原测试集，但提供完整可用的作者分类器和配套预处理，可在双方共同的新独立测试集进行本地同集比较；须确认该集合未出现在任何一方训练/选择数据中，并核对同源重叠。该比较不能替代本任务明确要求的原测试集及Table 1对照。

机器可读核验记录：`artifacts/official_test_set_audit.json`。本次未改变模型、划分、阈值及测试使用协议。
