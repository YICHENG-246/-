# 第3步：统一逐残基特征与正式均值对照

本阶段实现冻结 ESM2 的逐残基缓存，以及使用相同缓存均值的 `B0_residue_mean_mlp`。所有结果都是原训练集内部五折折外（OOF）结果，没有运行独立测试。

## 开始前的代码检查与修复

第1步的10项检查通过。随后检查外部补充的第2步代码，修复了以下具体问题：

1. 原 `B0_residue_mean_mlp` 仅改变名称，仍读取旧均值CSV。现在根据模型标识严格选择不同特征来源，新模型必须读取完整逐残基缓存索引；缓存缺失时直接报错。
2. 原折文件加载仅识别 `seq_sha256`，不能识别第1步使用的 `sequence_sha256`，且未校验协议锁。现在统一调用 `src.data.load_folds`，核对锁定哈希及所有行映射，不重新生成划分。
3. 原模型注册使用“模型标识或MLP架构”条件，会把未实现的V1等变体默认为MLP。现在只允许已实现基线，未来变体明确报未实现。
4. 原训练引擎重复实现指标，允许标签被整数转换、单类AUC写NaN。现在调用第1步严格指标接口。
5. 早停最小增益统一为已锁定协议的1e-6；增加确定性CUDA配置和安全的本地checkpoint重载。
6. 重载验证不仅比较概率，还核对保存的折划分和scaler的均值、方差、训练样本数，确保仅在对应训练折拟合。

## 特征定义

- 配置：`configs/embedding.json`。
- 权重：已有 `../.hf_cache/esm2_local`，记录并核对实际权重SHA256。
- 冻结全部ESM2参数，eval + inference_mode，float32，不使用TF32矩阵乘。
- 长度不超过1000完整编码；更长序列窗口1000、步长750，最后一个窗口保留完整尾部。
- 每个窗口剔除CLS/EOS/padding，取每个原始残基的640维向量。
- 重叠位置算术平均，恢复原始 `L×640`，所有残基必须被覆盖。
- 每个序列单独保存float32 NPY，不使用pickle，以序列SHA256命名。
- 每个NPY旁保存序列长度、窗口坐标、模型及配置哈希、数组文件哈希。
- 每个数据集索引保持原始行顺序，并记录源训练CSV哈希。Combined按序列哈希复用同一数组。
- 均值使用float64累加后转回float32，再送入与旧基线相同的MLP。改变的是编码规则，不应解释成新的下游网络结构贡献。

缓存目录：

```text
cache/esm2_fp32_w1000_s750_v1/
├─ extraction_lock.json
├─ residues/<sequence_sha256>.npy
├─ residues/<sequence_sha256>.json
└─ indices/
   ├─ Peptide_train.json
   ├─ Protein_train.json
   ├─ Combined_train.json
   └─ *_train_smoke.json
```

完整缓存包含2643个不同训练序列，共336538个残基。Combined的2643行全部复用前两类缓存。主缓存数组约0.80GiB，不重复存储Combined数组。没有生成独立测试缓存。

最长训练蛋白长度1487，实际窗口为 `[0,1000)` 和 `[750,1487)`，还原后为 `1487×640`。这不等同于完整长蛋白的ESM2全局注意力，窗口之间的全部残基交互仍有限制。

## 数据与训练接口

- `src.features.load_training_features(dataset, model_id)`：严格加载旧均值或新逐残基均值，返回对齐的行信息、特征和来源记录。
- `src.features.read_cached_residues(sequence)`：校验配置、窗口、内容哈希、长度、维度和数值。
- `src.data.ResidueDataset(dataset, row_indices)`：为第4步提供逐残基训练数据，保留原行号。
- `src.data.collate_residues(items)`：生成 `B×Lmax×640`、布尔mask、长度、标签、原行号及序列；padding为零但不参加有效位统计。
- `scripts/train.py --model B0_residue_mean_mlp`：与旧均值基线使用相同模型、固定折、优化器、早停和阈值。

## 从工作区根目录运行

```powershell
# 先做最长、最短和首条序列检查；smoke索引不能作为正式训练输入。
& '.\.envs\bitoxnet\python.exe' 'NeuroHiera\scripts\extract_residue_embeddings.py' --dataset ALL --smoke

# 提取所有训练序列，可中断后重跑；已存在数组要通过完整性检查才会复用。
& '.\.envs\bitoxnet\python.exe' 'NeuroHiera\scripts\extract_residue_embeddings.py' --dataset ALL

# 新基线试运行：两折、每折最多三轮。
& '.\.envs\bitoxnet\python.exe' 'NeuroHiera\scripts\train.py' --dataset ALL --model B0_residue_mean_mlp --smoke

# 正式对照：三套数据集各五折，仅使用训练集。
& '.\.envs\bitoxnet\python.exe' 'NeuroHiera\scripts\train.py' --dataset ALL --model B0_cached_mean_mlp
& '.\.envs\bitoxnet\python.exe' 'NeuroHiera\scripts\train.py' --dataset ALL --model B0_residue_mean_mlp

# 全部验收：16项检查、真实缓存、Combined复用、六组正式基线重载。
& '.\.envs\bitoxnet\python.exe' 'NeuroHiera\scripts\verify_stage3.py'
```

首次正式训练使用 `runs/<Dataset>_<Model>_seed42`。再次运行会生成时间后缀目录；验收脚本默认核验首次正式目录，避免挑选重复运行中的最佳结果。

## 输出与解读

- `artifacts/embedding_<Dataset>.json`：提取数量、复用数量、时间、完整标记。
- `artifacts/stage3_tests.txt`：测试日志。
- `artifacts/stage3_verification.json`：完整验收记录与代码哈希。
- `artifacts/stage3_cv_comparison.csv`：两种编码规则的三数据集五项OOF指标。
- `runs/<Dataset>_<Model>_seed42/`：配置、来源、权重、scaler、训练记录和折外预测。

第3步不会保证新均值表示在每个指标上优于旧表示。它建立后续卷积、分层注意力等变体所需的统一输入与正式基线。OOF数值不能直接当成Table 1独立测试突破，也不能根据这些OOF数值更改独立测试划分。

## 本次实际验收结果

16项自动检查全部通过。六组正式基线各完成五折，共30个折模型，均已重载权重和scaler复算；保存概率的最大复算误差为约1.11e-16，低于1e-6验收阈值。训练期间没有加载或评价独立测试集。

下表仅为训练集OOF，百分数列单位为%。完整精度与旧均值对照保存在 `artifacts/stage3_cv_comparison.csv`。

| 新逐残基均值MLP | Accuracy | Sensitivity | Specificity | MCC | AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Protein | 86.21 | 85.32 | 87.10 | 0.7243 | 93.12 |
| Peptide | 88.74 | 88.45 | 89.03 | 0.7748 | 94.80 |
| Combined | 87.44 | 86.15 | 88.73 | 0.7490 | 93.98 |

旧均值对照的Protein/Combined AUC分别为92.79%/93.49%，准确率为86.69%/87.93%。新编码的AUC略升而准确率略降；Peptide两种表示的五项OOF指标相同。本阶段没有依据这些结果重新调参，后续网络统一使用新残基缓存，以便区分编码变化与架构变化的贡献。
