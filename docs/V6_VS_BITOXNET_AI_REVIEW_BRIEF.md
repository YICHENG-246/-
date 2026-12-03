# V6 与原论文 BiToxNet：模型结构、参数和实验结果

**用途：**供另一位 AI 或研究者独立分析 V6 与论文模型的差异、性能差距及下一步实验。本文尽量把已观测事实、实现细节和未验证解释分开。  
**整理日期：**2026-11-18。  
**项目根目录：**`NeuroHiera/`；上一级含本地论文 PDF `BiToxNet_Wang_et_al_2026_BMC_Biology.pdf`。

## 0. 先读的结论和口径

1. **论文 BiToxNet 与自研 V6 是两种不同的下游架构。**它们共享 ESM2 预训练表征来源和相同原独立测试数据，但 V6 没有论文的十类描述符＋RFE＋BAN 融合路径。
2. **原独立测试集上，V6 在三个数据集的五项指标均低于论文 Table 1。**尤其 Peptide 的 Accuracy 差 `-8.54` 个百分点，Combined 的 Specificity 差 `-12.11` 个百分点；AUC 分别低 `4.09、4.07、2.95` 个百分点。
3. V6 的正式结果是**一个主种子（42）、一套原始超参数配置**。后续做了训练集内部的调参和消融，但没有据这些结果再次评价原独立测试集；不能把调参版 c5 的内部五折数值当作独立测试值。
4. 原测试集的历史反馈已经被研究团队看到。之后的结构或参数选择虽仍只依据训练集内部验证，也不能再宣称整个开发过程对该测试集完全盲。

## 1. 任务、数据与评价口径

目标为氨基酸序列的二分类：神经毒性正类 `1`、非神经毒性负类 `0`。Peptide 为长度不超过 50 的短肽，Protein 为长度至少 51 的蛋白；Combined 是两者合并，**不是第三个独立来源的外部样本集**。

| 数据集 | 训练样本 | 原独立测试样本 |
|---|---:|---:|
| Protein | 1240 | 310 |
| Peptide | 1403 | 351 |
| Combined | 2643 | 661 |

下文区分三种评价：

- **原独立测试：**论文 Table 1 与原版 V6 在同一原测试集上的结果，可逐项并排；论文报告值已四舍五入。
- **训练集五折 CV/OOF：**V6 和内部参照 B0 的开发评价，不能与论文独立测试直接计算“提升”。`pooled OOF AUC` 与五个折内 AUC 的算术平均也不是同一统计量。
- **单折开发验证：**调参、分支消融和门控实验，只说明该折现象，不能代表正式独立测试。

论文的阈值分别为 Protein `p>0.55`、Peptide `p>0.45`、Combined `p>0.50`；V6 三者固定为严格 `p>0.50`。Accuracy、Sensitivity、Specificity、MCC 会受阈值影响；**AUC 不依赖该单一阈值**。不应把五项差距全部解释成阈值差异。

## 2. 原论文 BiToxNet：论文描述的结构

原文：[Wang et al., *BMC Biology* 24:89 (2026), DOI 10.1186/s12915-026-02508-8](https://link.springer.com/article/10.1186/s12915-026-02508-8)。重点核对 Methods 的 “Overall architecture of BiToxNet”、Fig. 7、Table 1 和 “Implementation details”。

```text
序列 ── ESM2（esm2_t30_150M_UR50D，640 维表征） ── FC/GELU → 256 维 ─┐
                                                                        ├→ 多头 BAN 双线性交互/汇聚 → MLP/GELU → Sigmoid
序列 ── 10 类手工描述符 ── 拼接 ── RFE 特征选择 ── FC/GELU → 256 维 ─────┘
```

- 十类描述符包括 AAC、DPC、PAAC、CKSAAGP、BLOSUM62、Z-scale、PHYC、DDE、QSOrder、DistancePair。论文称 RFE 去掉冗余特征，两个模态再投影到统一的 256 维空间。
- BAN（Bilinear Attention Network）是原文核心：通过多头双线性交互融合 ESM2 与生化描述符，之后由 MLP 输出毒性概率。**V6 不含 BAN。**
- 论文方法段写明：Adam、初始学习率 `4e-4`、最大 100 轮、验证 AUC 连续 20 轮未改善即早停、二元交叉熵；RFE/参数选择采用训练部分内部交叉验证。与 V6 的训练设置并不相同。

**论文描述与当前公开代码的区别：**论文文字将 BAN 描述为残基级交互；但作者公开仓库当前的 `train.py` 将每条序列的 ESM 特征作为一个固定长度向量输入，`model.py` 中 BAN 对两路向量做双线性交互并带门控/跳连。当前 `train.py` 还使用 AdamW、学习率调度和 CrossEntropyLoss，而论文方法段写 Adam 与 BCELoss。因此，对“论文 Table 1 对应的实际运行实现是否逐残基执行 BAN”及确切训练配置应保持谨慎，不能仅凭论文措辞或当前主分支代码断言。仓库代码可能与发表时版本不同；本文以论文方法作为**论文结构**，把代码现状作为实现核对线索。[作者公开模型代码](https://github.com/Feng106-w/BiToxNet/blob/main/Code/model.py) · [作者公开训练代码](https://github.com/Feng106-w/BiToxNet/blob/main/Code/train.py)

## 3. 自研 V6：实际代码路径

配置：`configs/routed_model.json`；模型：`src/routed_model.py`；局部卷积：`src/layers.py`；分层汇聚：`src/hierarchical_layers.py`。V6 使用冻结 ESM2 `facebook/esm2_t30_150M_UR50D` 的**逐残基 640 维 float32 缓存**，下游可训练参数 `1,133,746`；此计数**不包括冻结 ESM2 约 1.5 亿参数**。

```text
每残基 ESM2(640) + 氨基酸可学习嵌入(16) + 固定残基属性(8)
    → 线性投影到 192 → 2 个多尺度残差卷积块（卷积核 3/7/15）
    → 11 项生化统计作为条件的片段内残基注意力
    → 每 128 残基成段，注意力汇聚＋最大池化 → 片段 Transformer → 深度向量 T(192)

有效残基 ESM2(640) → 掩码均值 → 输入 LayerNorm → 线性投影 → LayerNorm → 均值向量 M(192)

真实序列长度 → 2 维路由输入 → 小 MLP → Sigmoid 得 alpha
融合 F = alpha × T + (1 - alpha) × M
F(192) → 共享 MLP 分类头(128,64) → logit → Sigmoid 概率
```

### V6 参数细表

| 类别 | 固定参数与实际用途 |
|---|---|
| 冻结表征 | ESM2 `esm2_t30_150M_UR50D`，每残基 640 维；前向/缓存 float32；去掉特殊符号；长序列以 `window=1000, stride=750` 滑窗，重叠残基取算术均值；序列均值以 float64 累加后转 float32。 |
| 残基输入 | 20 种氨基酸的可学习嵌入 16 维；固定属性 8 维＝Z-scale 5 维＋Cys 指示 1 维＋正/反向相对位置 2 维；和 ESM2 640 维拼接，输入投影维度 `640+16+8=664 → 192`。 |
| 局部编码 | `num_blocks=2`；每块并行 depthwise 1D 卷积核 `[3,7,15]`，随后 1×1 卷积、线性混合、残差与 Dropout；隐藏维 192。 |
| 生化条件 | 原始描述符缓存有 `20 AAC + 400 DPC + 1 log1p_length + 11 统计 = 432` 维；V6 描述符编码器**只选择列 421–431 的 11 项统计**，不把 AAC/DPC/长度列直接喂入该编码器。11 项为 Cys 比例、正/负基团比例、电荷代理、疏水/芳香/极性基团比例、Gly/Pro 比例、Cys 间距均值/标准差、末端 Cys 比例。折内 StandardScaler 只在训练行拟合。11 维经 `11→32→64` 编码后仅条件化残基注意力。 |
| 分层汇聚 | `segment_size=128`，残基注意力内部维 64；片段特征为注意力加权和与最大值拼接后投影到 192；加入 CLS 与正弦位置编码，1 层显式 Transformer，4 头、每头 48 维，FFN `192→384→192`；CLS 输出作深度向量。 |
| 均值分支 | 对有效 ESM2 残基掩码均值；`LayerNorm(640) → Linear(640,192) → LayerNorm(192)`。它**不保留**内部 B0 的 StandardScaler 和 640→128→64 分类路径。 |
| 长度路由 | 输入为 `log1p(有效长度)/log1p(1000)` 和 `长度≤50` 指示；`Linear(2,8) → GELU → Linear(8,1) → Sigmoid`。最后线性层权重零初始化、偏置为 `logit(0.1)`，所以初始 `alpha=0.1`。 |
| 融合/输出 | `F=alpha×T+(1-alpha)×M`；共享头 `192→128→64→1`，前层含 LayerNorm/GELU/Dropout，输出原始 logit。无描述符直接晚注入，无类型专用残差头。 |
| 正则化 | 模型 Dropout `0.3`，AdamW weight decay `1e-4`；没有额外标为 L1 的约束。 |

### V6 原版训练与测试锁定参数

| 项目 | 数值 |
|---|---|
| 主种子 / 折数 | `42` / 固定 5 折；每个折独立从头初始化，折内种子按训练脚本为 `42+fold`。 |
| 优化器与损失 | AdamW；学习率 `1e-3`；weight decay `1e-4`；`BCEWithLogitsLoss`。 |
| Batch 与精度 | micro batch `16`，梯度累积得到 effective batch `64`；float32；最大 `100` 轮。 |
| 早停与阈值 | 监控验证 AUC，patience `15`，`min_delta=1e-6`；严格 `p>0.50`。 |
| 全训练集重训 | 每数据集重新初始化、seed 42；轮数只取原版五折最佳轮次的整数中位数。Protein `10` 轮，Peptide `20` 轮，Combined `9` 轮。没有按测试分数挑权重。 |

## 4. 论文与 V6 的结构差异

| 维度 | 论文 BiToxNet | V6 | 对解释结果的影响 |
|---|---|---|---|
| 生化知识 | 十类描述符拼接，RFE 选择，再投影 256 维 | 8 维逐残基属性早融合＋11 项统计用于注意力条件；不使用论文十类完整描述符/RFE | 两者接受的显式生化信息不同；不能把 V6 的结果视为“BAN 换成 Transformer”的单变量实验。 |
| ESM 路径 | 论文称 ESM2 表征投影到 256 维后与生化分支做 BAN | 冻结逐残基表征进 192 维卷积分层路径，另有独立均值路径 | V6 增加局部/片段层次，但也改变了原有 ESM 表征的使用方式。 |
| 融合位置/机制 | 两模态经多头 BAN 双线性交互，后接分类 MLP | 生化条件作用于残基注意力；深度 T 与均值 M 按长度门控加权 | V6 的 alpha 衡量的是两表示的混合权重，不是论文 BAN 权重，也不是信息贡献率。 |
| 训练与阈值 | 论文方法：Adam `4e-4`、patience 20、数据集阈值 0.55/0.45/0.50 | AdamW `1e-3`、patience 15、统一 0.50 | Accuracy 等差异受训练和阈值同时影响；AUC 差异不能用固定阈值解释。 |

## 5. 最重要的结果：同一原独立测试集

论文值来自 Table 1；V6 为原版固定方案的一次实测。Accuracy、Sensitivity、Specificity、AUC 单位为 `%`；MCC 无百分号；差值为 **V6－论文**，百分数指标的差值单位为百分点。

| 数据集 | 方法 | Accuracy | Sensitivity | Specificity | MCC | AUC |
|---|---|---:|---:|---:|---:|---:|
| Protein | 论文 BiToxNet | 92.30 | 89.70 | 94.80 | 0.8460 | 98.20 |
| Protein | V6 原版 | 88.39 | 89.03 | 87.74 | 0.7678 | 94.11 |
| Protein | 差值 | **-3.91** | -0.67 | **-7.06** | -0.0782 | **-4.09** |
| Peptide | 论文 BiToxNet | 96.00 | 94.90 | 97.10 | 0.9210 | 99.40 |
| Peptide | V6 原版 | 87.46 | 85.80 | 89.14 | 0.7497 | 95.33 |
| Peptide | 差值 | **-8.54** | -9.10 | -7.96 | -0.1713 | **-4.07** |
| Combined | 论文 BiToxNet | 92.70 | 94.60 | 90.90 | 0.8550 | 97.50 |
| Combined | V6 原版 | 86.08 | 93.35 | 78.79 | 0.7293 | 94.55 |
| Combined | 差值 | **-6.62** | -1.25 | **-12.11** | -0.1257 | **-2.95** |

| 数据集 | V6 原版五折最佳轮次 | 全训练重训轮数 | 测试门控 alpha 均值 | 测试样本 |
|---|---|---:|---:|---:|
| Protein | `[8,45,15,4,10]` | 10 | 0.0851 | 310 |
| Peptide | `[10,24,13,20,21]` | 20 | 0.0897 | 351 |
| Combined | `[31,8,26,9,9]` | 9 | 0.0718 | 661 |

alpha 初始值是 0.1，上述为**测试样本上模型输出的平均门控**，不是深度分支的信息贡献百分比。三个测试模型均已重载复算；原版 V6 的独立测试结果位于 `docs/V6_FINAL_TEST_REPORT.md` 和 `artifacts/v6_paper_independent_test_comparison.csv`。

## 6. 原版 V6 的训练内五折 OOF（不同于上表独立测试）

下表均为训练集 OOF，值域 0–1。内部 B0 仅作为诊断参照；它不是论文 BiToxNet。

| 数据集 | 模型 | Accuracy | Sensitivity | Specificity | MCC | pooled OOF AUC |
|---|---|---:|---:|---:|---:|---:|
| Protein | 自建 B0 | 0.8621 | 0.8532 | 0.8710 | 0.7243 | 0.9312 |
| Protein | V6 原版 | 0.8589 | 0.8403 | 0.8774 | 0.7182 | 0.9136 |
| Peptide | 自建 B0 | 0.8874 | 0.8845 | 0.8903 | 0.7748 | 0.9480 |
| Peptide | V6 原版 | 0.8810 | 0.8887 | 0.8732 | 0.7620 | 0.9392 |
| Combined | 自建 B0 | 0.8744 | 0.8615 | 0.8873 | 0.7490 | 0.9398 |
| Combined | V6 原版 | 0.8672 | 0.8622 | 0.8722 | 0.7344 | 0.9317 |

**注意：**在内部五折上，V6 Accuracy 在三个数据集都低于 B0；原独立测试的 Protein 则有 V6 高于 B0 的例外。不能混用 CV 与独立测试得出“所有场景 B0 都更好”或“V6 全面更好”。

## 7. 原测试之后追加的训练内调参与消融：只作诊断

这些实验在原 V6 测试结果披露后进行；不用于重写第 5 节原版 V6 的测试成绩。完整协议、8 组候选、每轮曲线及五项数据见 `docs/V6_CONTROLLED_TUNING_REPORT.md`。

### 分支对照：同一固定开发折、seed 42、共享初始权重

| 数据集 | 仅均值 AUC | 仅深度 AUC | 完整融合 AUC |
|---|---:|---:|---:|
| Protein | 0.9119 | 0.9037 | 0.9116 |
| Peptide | 0.9776 | 0.9749 | 0.9790 |
| Combined | 0.9324 | 0.9246 | 0.9379 |

深度单分支在三数据集均有区分能力，不能认定它“没有学到信息”。但 Combined 深度单分支最佳检查点的 eval 训练／验证 BCE 为 `0.078/0.527`，是过拟合线索。完整模型的深度投影梯度在单批诊断中很小；仅凭梯度大小不能证明其因果贡献。

### 固定开发折小搜索与门控

原配置 `c0=(lr 1e-3, wd 1e-4, dropout 0.3, alpha0 0.1)` 的 Combined 单折 AUC 为 `0.9379`。八组中单折最高的 `c5=(3e-4,1e-2,0.3,0.1)` 为 `0.9423`；但同一最佳检查点训练／验证 BCE 为 `0.007/0.540`，不是已解决过拟合。

门控初值 `0.1/0.3/0.5` 在同一折的 AUC 为 `0.9379/0.9362/0.9295`，最佳检查点平均 alpha 为 `0.052/0.133/0.367`。提高初值增大深度梯度，但没有提高该折 AUC。

`c5` 与 `c0` 在 Combined 同一开发折的三个种子配对 AUC 差为 `+0.004445/+0.006675/+0.003731`，平均 `+0.004950`，**未达到事先写定的平均至少 `+0.005` 确认门槛**。仍按用户要求把它标为**探索性候选**统一跑三数据集正式五折，不把结果当独立测试。

| 数据集 | V6 c5 五折 OOF Accuracy | MCC | pooled AUC | 对原 V6 的主要变化 |
|---|---:|---:|---:|---|
| Protein | 0.8540 | 0.7086 | 0.9134 | AUC 基本持平，MCC 下降。 |
| Peptide | 0.8831 | 0.7663 | 0.9446 | AUC、MCC 小升；敏感度下降、特异度上升。 |
| Combined | 0.8740 | 0.7480 | 0.9264 | Accuracy/MCC 提高，但 pooled AUC 下降。 |

Combined 的 c5 **五个折内 AUC 平均值**从原 V6 的 `0.9365` 升到 `0.9417`，但 pooled OOF AUC 从 `0.9317` 降到 `0.9264`。分解显示跨折正负样本排序 AUC 从 `0.930493` 降到 `0.922557`，抵消了折内改善；这提示概率尺度/跨折可比性问题，仍属 OOF 诊断。**c5 没有新的原独立测试结果，不应与论文 Table 1 直接比较。**

## 8. 请另一位 AI 重点回答的问题

1. 在第 5 节同一原测试集五项差距中，哪些更可能来自**输入信息差异**（十类描述符/RFE vs 11 项条件统计）、哪些可能来自**融合机制**（BAN vs 长度门控），哪些是训练或阈值因素？请明确证据与猜测，不把相关性当因果。
2. 为什么 V6 深度单分支有 AUC 信号，完整融合却难以在三个数据集稳定超过简单均值路径？如何设计不使用独立测试选择配置的最小后续对照？
3. 原版 V6 的均值路径并不保留 B0 的 StandardScaler 与分类器。怎样构建**保留完整强基线、只学习小幅可控修正**的公平消融，并确保同折初始化、预处理和验证一致？
4. Combined 的特异度偏低、Peptide 的总体下降、以及 c5 的“折内 AUC 改善但 pooled AUC 下降”，分别应怎样诊断？哪些可通过概率校准检验，哪些必须修改表示或训练？
5. 论文方法与作者当前公开代码对 BAN 输入粒度、优化器和损失的描述不完全一致。若要做严格架构对比，首先需要核实哪些代码版本、特征生成与模型检查点？

**约束：**原测试数据已被看过。任何后续参数、阈值或结构选择只能用训练集内部验证；原测试反馈须披露，新泛化结论需要未参与选择的独立确认数据。不能声称已经找到全局最优超参数或证明某分支无效。

## 9. 可核验来源

- 论文：[BiToxNet, BMC Biology 2026](https://link.springer.com/article/10.1186/s12915-026-02508-8)，本地 PDF `../BiToxNet_Wang_et_al_2026_BMC_Biology.pdf`；关注 Fig. 7、Table 1、Methods 和阈值段。
- 作者当前公开仓库：[模型代码](https://github.com/Feng106-w/BiToxNet/blob/main/Code/model.py)、[训练代码](https://github.com/Feng106-w/BiToxNet/blob/main/Code/train.py)。主分支可能随时间变化；不能假定当前代码与 Table 1 产生时逐字一致。
- V6 实现：`configs/routed_model.json`、`configs/embedding.json`、`configs/descriptors.json`、`src/routed_model.py`、`src/layers.py`、`src/hierarchical_layers.py`。
- 原版方案与结果：`artifacts/v6_final_plan.json`、`artifacts/v6_test_lock.json`、`docs/V6_FINAL_TEST_REPORT.md`、`artifacts/v6_paper_independent_test_comparison.csv`、`runs/<Dataset>_V6_routed_seed42/`、`runs/final/V6_routed_seed42/<Dataset>/`。
- 后续探索：`docs/V6_CONTROLLED_TUNING_REPORT.md`、`runs/v6_controlled_20261118/`、`runs/v6_confirmed_c5_20261118/`。其中 `decision.json` 记录三种子门槛未达及探索性五折例外；失败/中断目录未计入结果。
- 自建 B0 仅作辅助参照：`docs/B0_FINAL_TEST_REPORT.md`、`runs/<Dataset>_B0_residue_mean_mlp_seed42/`。
