# 任务三项目说明与 AI 开发交接文档

版本：2026-11-12。用途：将本文完整交给协助编程的 AI，使其理解项目背景、约束、目标模型、开发顺序和验收要求。

## 1. 请协助我完成什么

我正在完成“基于深度学习的多肽与蛋白质神经毒性预测”课程项目。当前进入核心任务：使用 PyTorch 自主设计并实现一个新的深度神经网络，在 BiToxNet 相同的 Protein、Peptide、Combined 数据集及原始独立测试集上进行训练和评价，与论文 Table 1 对比。

请根据本文逐阶段编写可运行代码。用户会使用其他工具或 AI 编写代码，再交由当前项目中的 Codex 检查、调用和验证。代码应适合 Windows、PyCharm 和命令行执行；默认使用项目已有 Python 环境。

**本次优先实现第 1、2 阶段：实验基础设施，以及冻结 ESM2 均值特征 + 自建 MLP 基线。**后续阶段的架构和接口应预留，但首次交付不要求一次完成全部新模型。

如果我在后续消息中明确要求某个阶段，就实现该阶段，并保持已验收的接口可用。允许根据实际文件解决常规实现细节，不必反复询问已在本文确定的事项；重大架构或评价协议变更需要明确说明依据。

## 2. 课程任务的硬性要求

1. 使用 PyTorch 自主构建神经网络。
2. 分别在 Protein、Peptide、Combined 三个数据集上训练模型。
3. 使用 BiToxNet 原始独立测试集，保持序列、标签及划分不变。
4. 同时报告 Accuracy、Sensitivity、Specificity、MCC、AUC。
5. 与 BiToxNet 论文 Table 1 比较，争取在三个数据集上取得提升。
6. 不能仅调用 BiToxNet 官方分类模型，也不能仅修改少量超参数后宣称自主创新。
7. 测试集不得参与训练、早停、特征选择、阈值选择、种子选择或架构选择。
8. 不得根据测试表现删除样本、修改标签、重划测试集、挑选有利运行或调整阈值。

性能突破是研究目标，不是代码应当预设的结果。必须如实报告未提升的结果和实现限制，不得编造指标。

## 3. 当前工作区与已有资源

工作区根目录：

```text
D:\2026研一大作业\高级人工智能大作业
```

主要资源：

```text
工作区/
├─ .envs/bitoxnet/                    # 已有 Python 环境
├─ .hf_cache/esm2_local/              # 已下载 ESM2 权重与配置
├─ BiToxNet/
│  ├─ Dataset/
│  │  ├─ Protein/train.csv、test.csv
│  │  ├─ Peptide/train.csv、test.csv
│  │  └─ Combined/train.csv、test.csv
│  ├─ Derived/                       # 已提取的传统与 ESM2 特征
│  ├─ Runs/                          # 已有 BiToxNet 近似复现实验
│  ├─ Code/                          # 原代码与复现脚本
│  └─ REPRODUCTION_STAGE*.md          # 复现过程、结果和近似选择
├─ BiToxNet_Wang_et_al_2026_BMC_Biology.pdf
├─ BiToxNet_supplement.pdf
├─ TASK3_LITERATURE_REVIEW.md
└─ TASK3_PROJECT_BRIEF_FOR_AI.md       # 本文
```

截至本文编写时，`NeuroHiera` 新项目目录尚未建立，新模型和新基线尚未实现。已有工作是 BiToxNet 可运行的近似复现、文献调研和新模型设计。

新代码统一放到工作区下的 `NeuroHiera`。读取已有原始数据、特征和权重，保持原复现结果可追溯。不要直接改写原数据或覆盖 `BiToxNet/Runs`。

## 4. 环境决定：继续使用已有环境

解释器：

```text
D:\2026研一大作业\高级人工智能大作业\.envs\bitoxnet\python.exe
```

已经实际检查到：

| 项目 | 情况 |
| --- | --- |
| Python | 3.10.20 |
| PyTorch | 2.5.1 |
| CUDA runtime | 12.1 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| 显存 | 约 8GB，查询值 8188 MiB |
| NumPy | 2.1.3 |
| Pandas | 2.2.3 |
| scikit-learn | 1.6.1 |
| Transformers | 4.48.3 |

已通过 GPU 张量前向、反向计算检查。**无须新建环境，也无须升级现有依赖。**若发现具体兼容性错误，再定位并提出最小修复方案。

使用 JSON 保存配置。ESM2 从本地目录加载；设置 Hugging Face 缓存到工作区 `.hf_cache`，避免写入其他缓存位置。当前基线只读取已有特征，不必重新加载 ESM2。

PyCharm 中使用上述解释器。代码通过脚本自身位置解析项目路径，避免依赖特定 working directory。Windows DataLoader 首版使用 `num_workers=0`，脚本入口使用 `if __name__ == '__main__':`。

## 5. 数据的准确含义

原始 CSV 包含 `Sequence`、`Label` 两列，正类 `1` 表示神经毒性，负类 `0` 表示非神经毒性。实现时必须校验列和标签，不允许把标签当作输入特征。

| 数据集 | 训练数 | 测试数 | 序列类型 |
| --- | ---: | ---: | --- |
| Protein | 1240 | 310 | 长度至少51 |
| Peptide | 1403 | 351 | 长度不超过50 |
| Combined | 2643 | 661 | 短肽与蛋白合并 |

已检查的训练集类别数：Protein 为620/620；Peptide 为701正类、702负类；Combined 为1321正类、1322负类。三个训练文件均未发现完全相同的重复序列。

Combined 的测试序列及标签集合等于 Protein 与 Peptide 测试集的合并，行顺序不同。因此：

- 不可直接按文件行号拼接或匹配特征，必须检查序列键和顺序。
- 三套结果之间存在样本重叠，不能当成三个独立外部数据源的验证。
- 三个任务分别训练；不能把包含某验证序列标签的 Combined 训练权重带入该序列所在的 Peptide/Protein 验证折。

现有特征位于 `BiToxNet/Derived/<Dataset>/`，包括 `esm_train.csv`、`esm_train.json`，以及对应 test 文件。ESM2 CSV 每行640维，标签来自原始 CSV。必须使用 metadata 的原始输入哈希、序列顺序哈希核对行对齐，并记录本次实际读取的特征文件哈希。

## 6. 论文基准与既有复现的区别

BiToxNet Table 1 的独立测试结果：

| 数据集 | Accuracy (%) | Sensitivity (%) | Specificity (%) | MCC | AUC (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Protein | 92.3 | 89.7 | 94.8 | 0.846 | 98.2 |
| Peptide | 96.0 | 94.9 | 97.1 | 0.921 | 99.4 |
| Combined | 92.7 | 94.6 | 90.9 | 0.855 | 97.5 |

这些是论文报告值，不能替换成本地复现值。Table 1 的数值经过四舍五入，小幅超出不自动意味着稳健提升。

论文使用 Protein 0.55、Peptide 0.45、Combined 0.50 的固定阈值。我们的主实验阈值预先统一固定为0.50，比较时如实说明这一协议差异；不依据测试结果回调阈值。

**一个重要的表述纠正：**论文公式描述了逐残基的 `L×256` 表示；公开模型代码实际按每条序列一个向量进行融合。我们当前复现脚本把 ESM2 残基取均值，并对长蛋白进行非重叠256残基切片。这些具体处理不能全部归因为论文原模型的设计。

公开 BAN 代码的注意力权重落在融合头维度上，不能直接解释为残基注意力。论文还报告短肽到蛋白、蛋白到短肽的跨类型 AUC 为0.641、0.736。这为类型适配提供了研究依据，但不是新模型一定提升的证明。

既有复现已经查看过原测试集结果，因此不能声称团队对测试集完全盲。新的方法开发仍应只依据训练集内部验证，并记录正式测试次数和决策过程。

## 7. 拟实现的新模型：NeuroHiera

模型定位：冻结蛋白语言模型，使用自建 PyTorch 网络联合学习局部残基模式、片段关系、理化信息和类型差异。

总体数据流：

```text
氨基酸序列
  ├─ 冻结 ESM2-150M → 每残基 L×640 表示
  ├─ 残基属性 → 氨基酸编码、Z-scale、Cys指示、相对位置
  └─ 全局描述符 → AAC、DPC、理化与Cys分布统计

每残基表示与属性拼接 → 投影到192维
  → 两层多尺度残差卷积（核3/7/15）
  → 理化条件注意力，残基汇聚为片段
  → 一层轻量片段Transformer，片段汇聚为序列
  → 加入ESM2均值旁路，门控融合全局理化表示
  → 共享分类头 + 类型残差分类头
  → 一个logit → sigmoid概率
```

### 7.1 固定的 ESM2 编码方式

- 模型为现有 `esm2_t30_150M_UR50D`，640维，首版冻结参数。
- 长度不超过1000时完整输入。
- 更长序列采用窗口1000、步长750，覆盖全序列，不截掉尾部。
- 对重叠残基的表示平均合并，恢复原始 `L×640`；移除 CLS/EOS/padding。
- ESM2 必须处于 eval/inference 模式。缓存参数、模型权重哈希、输入哈希、序列长度及行顺序。
- 可以用小 batch 提取，依据实际显存设置；下游训练不需要同时驻留 ESM2。
- 该方法仍不等同于完整长序列的 ESM2 注意力，不能宣称恢复了窗口间的所有残基交互。

### 7.2 残基属性与局部网络

- 氨基酸可学习 embedding、5维 Z-scale、Cys指示、N/C端相对位置。
- Z-scale 数值表与来源固定，不使用目标标签生成残基属性。
- 拼接 ESM2 特征并投影至192维。
- 两层多尺度深度可分离一维卷积，每层核大小3/7/15，融合后使用残差、LayerNorm、GELU和dropout。
- padding 在卷积块后重新置零，所有汇聚使用有效位掩码；不能让填充长度成为预测线索。

### 7.3 分层汇聚与理化条件

- 先对完整残基序列做卷积，再按连续128残基组成汇聚片段；尾段保留，短肽只有一个片段。
- 片段内使用条件注意力和最大池化，投影为统一片段向量。
- 全局理化表示 `b` 参与残基打分：`e_i = w^T tanh(W_h h_i + W_b b)`。
- 有效残基间 softmax 后加权汇聚，padding 不参加 softmax 和最大池化。
- 片段间加入位置编码，使用一层、四个注意力头的轻量 Transformer。
- 保留 ESM2 全序列掩码均值旁路。
- 全局描述符对短肽、蛋白使用同一规则，先采用 AAC20维、DPC400维和少量有定义的理化/Cys统计；无需复刻全部传统描述符或 RFE。
- 描述符名称、顺序、公式和极短序列边界处理必须记录。标准化只在相应训练折拟合。
- 末端逐特征门控：`g = sigmoid(W_g[z_seq;b])`，`z = LayerNorm(z_seq + g * W_b b)`。

### 7.4 类型适配

最终 logit 为共享分类头输出，加对应类型的轻量残差头输出：

```text
logit = shared_head(z) + peptide_head(z)   当 L<=50
logit = shared_head(z) + protein_head(z)   当 L>50
```

Combined 使用一个模型同时训练共享部分和两个类型分支；路由仅取决于输入长度。Peptide、Protein 分别训练各自模型。首版不增加额外对比损失、结构预测、原子图或大规模微调。

## 8. 统一的训练与评价协议

1. 固定种子42用于初始开发，训练集内部五折分层。Combined 以“标签×类型”分层；保存 fold 索引，所有结构变体复用。
2. scaler 只在每折训练部分 fit，验证部分只 transform；完整训练集重训时重新 fit 完整训练集。
3. 首版损失为 `BCEWithLogitsLoss`，网络输出一个原始 logit。训练时不要在损失前重复 sigmoid。
4. 以验证 AUC 选择早停 checkpoint，主指标计算使用预测概率，固定分类规则 `probability > 0.50`。
5. 验证期间必须 eval + no_grad/inference；验证后恢复 train。
6. 首版参数固定为 AdamW、lr=1e-3、weight_decay=1e-4、batch_size=64、最多100轮、patience=15、dropout=0.3。后续仅基于训练集内部验证修改并记录。
7. 保存每折最佳 checkpoint、scaler、epoch记录和折外概率。折外结果是模型开发验证，经过早停和选型后不应宣称为完全无偏的最终泛化估计。
8. 最终方案锁定后，以各折最佳轮数中位数作为完整训练集重训轮数，重新初始化网络、优化器和scaler。主实验使用该单模型，不能根据测试选择“最佳折”。
9. 后续稳定性检查预先指定种子42、2026、3407；默认42为主结果，其余用于波动分析，不以最高测试分数挑种子。模型集成若开展，应另列实验。
10. 默认 train 与 smoke 命令不加载独立测试特征和标签。原始数据审计可以核对测试文件完整性，但不得提供训练选型用的测试性能。
11. 正式 test 入口只在方案锁定后运行，保存测试运行记录；已有输出时避免静默覆盖。

指标 JSON 统一保存小数：Accuracy、Sensitivity、Specificity、AUC 为0至1，MCC 为-1至1。展示表再转为百分比。混淆矩阵固定标签顺序 `[0,1]`，保存 TN/FP/FN/TP。AUC 必须使用连续概率计算。

## 9. 八个开发阶段与交付文件

### 阶段1：实验协议、数据和环境

文件：`configs/protocol.json`、`src/data.py`、`src/metrics.py`、`src/utils.py`、`scripts/check_environment.py`、`scripts/audit_data.py`。

交付：环境快照、数据审计JSON、固定折划分CSV、指标函数。检查原文件、标签、序列、行顺序、划分覆盖和完全相同序列交叉情况。发现问题先报告，不擅自删除或重划独立测试。

验收：每条训练序列恰好属于一个验证折；每折训练与验证互斥；三个数据集计数正确；审计可复算。

### 阶段2：现有均值特征 + MLP 基线（本次重点）

文件：`configs/baseline.json`、`src/models.py`、`src/engine.py`、`scripts/train.py`、`scripts/verify_run.py`。

基线标识：`B0_cached_mean_mlp`。结构：

```text
已有640维ESM特征
→ 折内StandardScaler
→ Linear(640,128) → LayerNorm(128) → GELU → Dropout(0.3)
→ Linear(128,64) → GELU → Dropout(0.3)
→ Linear(64,1)
```

先 smoke：两个折、每折最多三轮，检查训练到保存再到重载。随后分别运行三个数据集的正式五折验证。smoke 和正式运行使用不同输出目录；smoke 不得作为正式结果。

验收：每条训练样本恰有一个折外概率；五项指标可复算；重载权重和scaler后的概率与保存值一致，允许合理浮点误差（例如最大绝对差不超过1e-6）；默认完全不评价独立测试。

### 阶段3：统一逐残基缓存与正式均值对照

文件：`configs/embedding.json`、`scripts/extract_residue_embeddings.py`，扩展 `src/data.py`、`src/models.py`。

先仅提取训练序列。建议逐序列缓存，或采用不需要整批padding的大规模二进制格式；不要把全部残基展开为巨大的CSV。缓存路径与原始行的映射写入索引文件。

对新缓存掩码均值后，训练相同MLP，标识 `B0_residue_mean_mlp`。此后新网络全部使用相同缓存，避免将“编码规则变化”误认为网络创新收益。阶段2基线仍保留。

验收：每条缓存有效长度等于原序列长度；覆盖所有残基；缓存来源可追溯；同一套缓存上的均值基线可训练。

### 阶段4：多尺度局部编码

文件：新增 `src/layers.py`、`configs/neurohiera.json`，扩展 `src/models.py`。

先实现残基属性融合、多尺度卷积，仍采用均值汇聚，标识 `V1_local`。不要同时加入所有后续模块，以便判断局部编码是否有效。

验收：不同长度batch可训练；padding不会改变eval结果；与正式均值基线使用同一缓存和折划分。

### 阶段5：分层注意力和理化融合

文件：新增 `src/descriptors.py`、`scripts/build_descriptors.py`；扩展 `src/layers.py`、`src/models.py`。

先实现不带理化条件的分层注意力，标识 `V2_hierarchical`；再加入描述符条件和门控，标识 `V3_physchem`。所有参数化预处理保存在相应折中。

验收：单片段与多片段均可训练，尾段不丢弃；注意力和池化正确处理掩码；每种描述符定义明确、无NaN。

### 阶段6：类型适配与完整模型

文件：扩展 `src/models.py`、`configs/neurohiera.json`。

加入共享头与类型残差头，标识 `V4_full`。检查Combined两种类型都参与训练，相应残差头均获得梯度。

验收：三个数据集分别训练入口可运行；模型不依赖外部预测器；类型路由仅使用序列长度。

### 阶段7：消融、结构选择、稳定性

文件：新增 `scripts/run_experiments.py`、`scripts/summarize_results.py`。

比较 B0_residue、V1、V2、V3、V4。对完整模型再分别移除理化条件、末端门控、类型残差头，检验各自贡献。所有变体重新训练，不在已训练模型上临时置零代替训练消融。

汇总每折与折外五项指标、参数量、训练时间。结构选择依据预先声明的验证AUC，兼顾固定阈值MCC，保留所有运行结果。对选定方案做多种子稳定性检查。

验收：能够解释每项提升对应的改变；不以测试表现筛选模型；形成锁定配置与实验记录。

### 阶段8：完整训练、独立测试、最终报告

文件：新增 `scripts/evaluate_test.py`，扩展 `scripts/train.py`、`scripts/summarize_results.py` 和 `README.md`。

依据已确定轮数完整重训，生成测试所需同规则特征；运行原独立测试集；输出五项指标、混淆矩阵、ROC、逐行概率、权重和与Table 1对照表。数据量较小时可补充bootstrap置信区间。解释性分析可用残基/片段遮挡检验注意力提示，不能仅靠注意力权重断言生物学机制。

验收：权重及预处理可重载复算测试概率；输入测试文件哈希与原始文件一致；表格明确区分CV、本地复现、论文报告和新模型独立测试结果。

## 10. 建议目录与运行接口

```text
NeuroHiera/
├─ README.md
├─ configs/
│  ├─ protocol.json
│  ├─ baseline.json
│  ├─ embedding.json
│  └─ neurohiera.json
├─ src/
│  ├─ __init__.py
│  ├─ data.py
│  ├─ metrics.py
│  ├─ utils.py
│  ├─ models.py
│  ├─ engine.py
│  ├─ layers.py
│  └─ descriptors.py
├─ scripts/
│  ├─ check_environment.py
│  ├─ audit_data.py
│  ├─ train.py
│  ├─ verify_run.py
│  ├─ extract_residue_embeddings.py
│  ├─ build_descriptors.py
│  ├─ run_experiments.py
│  ├─ evaluate_test.py
│  └─ summarize_results.py
├─ artifacts/                         # 审计、划分、环境记录
├─ cache/                             # 后续残基与描述符缓存
└─ runs/                              # 新项目实验结果
```

文件按阶段建立，不需要提前填充空实现。建议接口如下，具体命令写进README并确保从工作区根目录可运行：

```powershell
& '.\.envs\bitoxnet\python.exe' 'NeuroHiera\scripts\check_environment.py'
& '.\.envs\bitoxnet\python.exe' 'NeuroHiera\scripts\audit_data.py'
& '.\.envs\bitoxnet\python.exe' 'NeuroHiera\scripts\train.py' --dataset Peptide --model B0_cached_mean_mlp --smoke
& '.\.envs\bitoxnet\python.exe' 'NeuroHiera\scripts\train.py' --dataset Peptide --model B0_cached_mean_mlp
& '.\.envs\bitoxnet\python.exe' 'NeuroHiera\scripts\verify_run.py' --run-dir '<实际运行目录>'
```

Protein、Combined 通过 `--dataset` 切换，不能要求人工改源码。每次运行目录至少包含：

```text
config.json、environment.json、provenance.json
fold_metrics.csv、oof_predictions.csv、summary.json
fold_1/ ... fold_5/
  model.pt、scaler.joblib、history.csv
```

折外预测至少包含原始行号、序列标识或哈希、label、fold、probability。配置和checkpoint应足够重建网络。只有完成完整重训或独立测试时才添加相应 `final/`、`test_predictions.csv` 等产物，不能生成占位测试指标。

## 11. 每次代码交付请包含

1. 本阶段新增或修改的完整文件及用途，避免只有伪代码。
2. 运行顺序、PyCharm参数和命令行示例。
3. 已验证的内容与实际运行结果；未执行的训练明确标明。
4. 输出位置、关键文件示例及如何复算指标。
5. 与本文的任何偏离、原因和影响。

首次交付完成阶段1、2即可：先打通审计、MLP、训练、保存、重载验证，再推进逐残基缓存和新架构。

## 12. 阅读资料

- BiToxNet，BMC Biology 2026：https://link.springer.com/article/10.1186/s12915-026-02508-8
- NTxPred2，Protein Science 2025：https://doi.org/10.1002/pro.70200
- ESM-2，Science 2023：https://doi.org/10.1126/science.ade2574
- CAPTP，Bioinformatics 2024：https://doi.org/10.1093/bioinformatics/btae297
- ToxDL，Bioinformatics：https://doi.org/10.1093/bioinformatics/btaa656
- ToxiPep，CSBJ 2025：https://pmc.ncbi.nlm.nih.gov/articles/PMC12171765/

NTxPred2、BiToxNet直接研究神经毒性；其他一般毒性工作提供架构启发，其数据和分数不能直接与本任务横向比较。本文的新结构是待检验的设计方案，不能包装成已发表或已验证的结果。
