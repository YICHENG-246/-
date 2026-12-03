# 完整框架接通：第5、6步工程交付

本阶段按调整后的流程连续实现分层注意力、理化条件融合、类型适配。**默认只做固定第1折、最多3轮的开发训练，不逐模块运行五折，也不评价独立测试集。**完整模型正式五折属于后续统一实验。

## 目前的模型

| 标识 | 内容 |
| --- | --- |
| B0_cached_mean_mlp | 旧ESM2均值对照，保留既有结果 |
| B0_residue_mean_mlp | 第3步统一残基缓存均值对照 |
| V1_local | 第4步多尺度局部卷积，已有五折结果 |
| V2_hierarchical | 局部卷积 + 残基到片段、片段到序列的分层汇聚 + 均值旁路 |
| V3_physchem | V2 + 全局描述符条件注意力 + 门控残差融合 |
| V4_full | V3 + 共享分类头与类型残差头，当前默认完整模型 |

V2/V3本阶段做构建与梯度检查；V4在三个数据集各做一次固定单折短训练。没有根据单折分数挑选最优变体或调整超参数。

## 完整数据流

```text
冻结的 L×640 ESM2缓存 + 氨基酸编码与8维残基属性
  → 192维投影 → 两层3/7/15多尺度残差卷积
  → 每128残基一个汇聚片段
      残基注意力 + 掩码最大池化 → 192维片段表示
  → 片段位置编码 + CLS + 一层四头Transformer
  → 序列表示 + 完整ESM2残基均值的线性旁路

AAC20 + DPC400 + 12项组成/理化代理统计
  → 当前训练折StandardScaler → MLP编码为64维
  → 条件输入上述残基注意力
  → 逐特征门控残差融合上述序列表示

融合表示 → 共享分类logit + 对应类型残差logit
  → 神经毒性概率
```

类型仅由有效残基数确定：不超过50为Peptide，否则为Protein。两个残差头末层初始为零，模型起步由共享头判断，再学习类型修正；不调用缺席类型的头。

Transformer自行实现Q/K/V、多头注意力、前置LayerNorm、前馈网络和残差连接。位置编码是确定性的正弦编码，不因同批次其他序列长度而改变已有片段位置。

## 全局描述符的定义与缓存

定义见 `configs/descriptors.json`，列顺序由 `src/descriptors.py:descriptor_names` 固定。

- AAC：20类残基频率，除以L。
- DPC：400种有向相邻残基对频率，除以L-1；L=1时全部为0。
- 12项统计：log(1+L)、Cys比例、正/负残基组比例、电荷组成代理、选定疏水/芳香/极性/GP组比例、相邻Cys相对间距均值和总体标准差、两端5残基并集的Cys比例。
- 电荷组成代理定义为(K+R-D-E)/L，不代表指定pH的物理净电荷，不计算未经定义的pI。
- 描述符仅依赖序列，不使用标签。全训练集预计算这些确定性描述符不涉及拟合；StandardScaler必须每折仅fit该折训练行。
- Combined按序列键复用与Protein、Peptide完全相同的描述符。

缓存位于 `cache/descriptors_v1/<Dataset>_train.npy` 及JSON。记录数组、原始训练文件、列顺序、定义和实现的哈希；没有生成独立测试特征。现有文件不一致时拒绝覆盖，算法升级应创建明确的新缓存版本。

## 掩码和边界

- 长蛋白不截断，尾片段保留。
- CLS始终有效，注意力排除无效片段的key。
- 对空片段先处理softmax输入，避免全负无穷造成NaN；空片段的注意力权重与输出显式置零。
- 最大池化排除padding；空片段的最大值显式置零。
- 每个Transformer块重新清零无效token。
- 类型路由从mask统计真实长度，不信任外部提供的类型标签。
- 单残基、单片段、跨50/51边界、多片段以及同批次有更长伙伴的情况均有检查。

## 新增文件与入口

| 文件 | 职责 |
| --- | --- |
| `configs/full_model.json` | 完整模型及默认单折开发设置 |
| `configs/descriptors.json` | 432维描述符定义 |
| `src/descriptors.py` | 确定性描述符和缓存完整性加载 |
| `src/hierarchical_layers.py` | 条件汇聚、片段Transformer、门控融合 |
| `src/full_model.py` | V2/V3/V4共享实现 |
| `src/full_engine.py` | 折内标准化、单折开发、显式五折、重载验证 |
| `scripts/build_descriptors.py` | 构建训练描述符 |
| `scripts/verify_full_framework.py` | 完整工程验收 |
| `tests/test_full_model.py` | 新增功能与边界检查 |

`src/models.py`注册所有变体。`scripts/train.py`默认模型改为V4_full；完整模型默认单折开发。旧B0/V1接口保留，调用时明确传模型标识。`scripts/verify_run.py`能识别完整模型运行目录。

## 推荐运行方式

在工作区根目录执行：

```powershell
# 只构建训练描述符，可重复核验
& '.\.envs\bitoxnet\python.exe' 'NeuroHiera\scripts\build_descriptors.py'

# 本阶段实际执行：各数据集固定第1折，最多3轮
& '.\.envs\bitoxnet\python.exe' 'NeuroHiera\scripts\train.py' --dataset ALL --model V4_full

# 一个开发运行的权重、scaler、预测和指标核对
& '.\.envs\bitoxnet\python.exe' 'NeuroHiera\scripts\verify_run.py' --run-dir 'NeuroHiera\runs\development\Combined_V4_full_seed42'

# 功能检查、合成小样本学习检查、三个开发运行的重载核对
& '.\.envs\bitoxnet\python.exe' 'NeuroHiera\scripts\verify_full_framework.py'
```

开发结果位于 `runs/development/<Dataset>_V4_full_seed42`，保存 `validation_predictions.csv` 和 `validation_metrics`，不伪装为全量OOF。

重复运行不会覆盖已有目录。可指定单个数据集和新的 `--run-dir`。开发折可用 `--fold` 选择，短训练轮数用 `--dev-epochs` 指定；默认仍为第1折、3轮。

以后统一正式实验才使用下面的命令，**本阶段没有执行它**：

```powershell
& '.\.envs\bitoxnet\python.exe' 'NeuroHiera\scripts\train.py' --dataset ALL --model V4_full --fivefold
```

`--fivefold`不能与`--smoke`、`--fold`、`--dev-epochs`混用。正式模式才生成全训练集 `oof_predictions.csv`；验证器检查实际覆盖了全部五折。

## 验收与解释范围

验收报告为 `artifacts/full_framework_verification.json`，日志为 `artifacts/full_framework_tests.txt`。验收包含：

1. 新旧功能检查：描述符边界、padding与空片段、条件作用、各模块梯度、类型路由、权重重建。
2. 四个合成样本的容量检查，关闭dropout、固定60步，检查网络能否学习。该诊断不使用真实标签，不是模型性能估计，也不用于选择真实训练超参数。
3. 三个单折短训练的真实权重、fold行号、描述符scaler均值/方差及样本数、预测概率和五项指标重算。
4. Combined与两个来源数据集的相同序列描述符完全一致。

通过验收说明完整网络和训练流程已接通，不说明已优于B0或BiToxNet。单折三轮分数不足以与此前100轮上限的五折结果直接比较。

历史基线与V1权重、数值报告均保留。V1训练源码快照在 `artifacts/stage4_source`；共享代码已进入新版本，旧阶段严格源码哈希验收应使用对应归档版本。本次新代码和配置另存于 `artifacts/full_framework_source`。
