# 第4步：多尺度局部残基编码

本阶段将第3步的冻结ESM2残基缓存接入自主实现的 `V1_local / LocalResidueCNN`。仍使用均值汇聚，不包含分层注意力、全局理化描述符融合或类型专用头。

## 结构与文件

```text
ESM2每残基640维
  + 可学习氨基酸embedding16维
  + Z-scale5维、Cys指示1维、N/C端相对位置2维
→ 拼接664维
→ Linear(664,192) + LayerNorm + GELU + Dropout
→ 两层多尺度残差块
   每层：LayerNorm → 并行深度可分离Conv1d(3/7/15)
       → 拼接 → Linear(576,192) → Dropout → 残差
→ LayerNorm → 有效残基掩码均值
→ Linear(192,128) + LayerNorm + GELU + Dropout
→ Linear(128,64) + GELU + Dropout
→ Linear(64,1)，输出logit
```

总可训练参数为617489。ESM2权重未参与训练，模型只读取第3步的缓存。

| 文件 | 作用 |
| --- | --- |
| `configs/neurohiera.json` | V1结构、训练精度、微批次、梯度累积与早停 |
| `configs/residue_properties.json` | 固定氨基酸顺序、Z-scale表、位置定义及来源 |
| `src/layers.py` | 残基投影、padding清零、多尺度残差块与掩码均值 |
| `src/local_data.py` | 属性编码、变长batch、内存缓存数据集 |
| `src/models.py` | 注册和构建LocalResidueCNN，基线接口保留 |
| `src/local_engine.py` | 五折训练、梯度累积、日志、保存与重载验收 |
| `scripts/train.py` | `--model V1_local`分派到新引擎 |
| `scripts/verify_run.py` | 自动识别局部网络并进行重载检查 |
| `tests/test_stage4.py` | 属性、padding、梯度、重建和累积边界检查 |
| `scripts/verify_stage4.py` | 完整阶段验收及与正式残基均值基线的比较 |

Z-scale从已有环境的 `peptides.tables` 固化，沿用现有复现脚本对C.Z3、E.Z4的两项修正，来源写在配置中。训练不再依赖该包；不使用标签生成属性。

## 掩码与归一化

- padding的ESM向量、属性和氨基酸ID先清零，再投影。
- 每个卷积块在空间卷积前、残差输出后清零padding，避免多个块之间传播无效位置的偏置。
- LayerNorm逐残基作用，不统计其他样本或padding；最终只对有效残基取均值。
- 与均值MLP的折内StandardScaler不同，本模型直接学习LayerNorm参数，不拟合全数据总体均值或方差。
- 保存 `preprocessing.json`，记录训练行、验证行、固定属性哈希及没有拟合总体scaler的事实。

因此，本阶段V1与B0的差异包括属性、投影、卷积和归一化，不能仅凭二者指标差异将收益全部归因于卷积。后续消融可用相同投影和属性、但卷积块数为0的模型作为进一步对照；本次没有依据独立测试表现选择结构。

## 实验规则

- 保持原训练/测试文件、原第1步固定五折、第3步缓存不变。
- 每数据集分别训练，使用共享的类定义但独立参数。
- 仍采用AdamW、学习率1e-3、weight decay1e-4、最多100轮、验证AUC早停15轮、最小增益1e-6、固定阈值0.50。
- 首版float32训练及验证。微批次16，累积4个微批次后更新，名义有效批次64。
- 最后不足64条的更新按实际组内样本数归一化，避免最后一组被错误缩小。
- 每折种子为42+折编号；默认主种子42，不基于测试结果挑种子。
- 逐残基缓存验证后加载内存，五折共用，减少反复磁盘读取。运行时无需加载ESM2模型。
- 试运行是两折、每折最多三轮，独立目录，不作为正式结果。
- 正式模型不在本阶段评价独立测试集，也不根据已有论文分数调整阈值。

## 从工作区根目录运行

```powershell
# 试训练
& '.\.envs\bitoxnet\python.exe' 'NeuroHiera\scripts\train.py' --dataset ALL --model V1_local --smoke

# 检查某个试运行
& '.\.envs\bitoxnet\python.exe' 'NeuroHiera\scripts\verify_run.py' --run-dir 'NeuroHiera\runs\smoke\Protein_V1_local_seed42'

# 正式五折：Protein、Peptide、Combined依次执行
& '.\.envs\bitoxnet\python.exe' 'NeuroHiera\scripts\train.py' --dataset ALL --model V1_local

# 全部验收及结果汇总
& '.\.envs\bitoxnet\python.exe' 'NeuroHiera\scripts\verify_stage4.py'
```

V1输出目录已存在且非空时会明确报错，避免覆盖实验。重复实验请使用单个数据集和新的 `--run-dir`；阶段验收默认核对首次主种子正式目录。

每折包括 `model.pt`、`history.csv`、`preprocessing.json`、`result.json`。顶层包含配置、环境、来源、五折指标、逐行OOF预测和汇总。运行来源记录实现文件、缓存、折划分和属性配置哈希；验证时会检查这些文件是否仍与训练时一致。

验收脚本重载全部15个折模型，检查验证行与固定划分一致、训练/验证互斥、归一化记录、预测概率和五项指标，生成：

- `artifacts/stage4_verification.json`
- `artifacts/stage4_tests.txt`
- `artifacts/stage4_cv_comparison.csv`
- `artifacts/stage4_source/`：本阶段实现与配置的内容快照，供后续阶段修改共享代码时追溯

这一步的输出是训练集开发验证结果，不是Table 1的独立测试结果。第5步才继续增加分层注意力和理化条件融合。

## 本次实际验收与结果

23项检查全部通过。三个数据集各完成五折，共15个正式局部网络模型，全部完成权重重载、固定划分与预处理记录核验、概率和五项指标复算。最大重载概率误差约1.11e-16，低于1e-6验收要求。CUDA张量分配峰值约0.73GiB，这不包括驱动、其他程序及PyTorch预留内存。

V1在固定0.50阈值下的训练集OOF结果如下，百分数列单位为%。

| 数据集 | Accuracy | Sensitivity | Specificity | MCC | AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Protein | 85.16 | 84.19 | 86.13 | 0.7034 | 91.15 |
| Peptide | 89.09 | 89.87 | 88.32 | 0.7820 | 94.26 |
| Combined | 85.40 | 85.09 | 85.70 | 0.7079 | 92.76 |

与同一残基缓存的 `B0_residue_mean_mlp` 比较：

| 数据集 | Accuracy变化（百分点） | MCC变化 | AUC变化（百分点） |
| --- | ---: | ---: | ---: |
| Protein | -1.05 | -0.0209 | -1.97 |
| Peptide | +0.36 | +0.0072 | -0.55 |
| Combined | -2.04 | -0.0411 | -1.21 |

结果不支持V1在三个数据集上全面优于均值基线。Peptide敏感度上升而特异度下降；Protein和Combined的主指标下降。训练日志显示训练损失下降与验证AUC波动并存，提示应关注小样本拟合与汇聚方式，不能仅增加模型复杂度就认定会提升。

本次没有依据这些结果追加调参或挑选种子。保留B0、V1、每折历史与权重，作为第5步及后续消融的参照；若要单独判断卷积的因果贡献，还需使用相同投影和属性、去掉卷积的对照。独立测试仍留到最终方案锁定后评价。
