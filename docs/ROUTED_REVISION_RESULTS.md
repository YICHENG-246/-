# V6 修订工程验收

2026-11-17完成。研究假设与训练前登记见`ROUTED_FUSION_REVISION.md`。

## 已完成

- 新增`src/routed_model.py`，模型标识`V6_routed`；接入模型工厂、训练与重载核验入口。
- `configs/routed_model.json`独立保存配置。旧B0/V4架构与运行目录保留。
- 使用现有`.envs/bitoxnet`环境，无需重新安装。
- 全部42项单元检查通过，其中9项是新版融合信息路径、padding、梯度与重建检查。
- Protein、Peptide、Combined分别完成固定第1折、最多3轮的开发训练；三个检查点均完成重载与五项指标复算。最大概率差1.11e-16。
- 参数量1,133,746；原V4为1,268,435，减少约10.6%。这不是充分的小容量控制实验。
- 本轮没有评价独立测试集，阈值保持严格p>0.5。

## 开发结果

仅单折3轮工程试运行；不是正式五折，不作为模型选择定论，不与论文独立测试或不同训练预算的模型直接比较。

| 数据集 | 最佳轮次 | Accuracy (%) | Sensitivity (%) | Specificity (%) | MCC | AUC (%) |
|---|---:|---:|---:|---:|---:|---:|
| Protein | 3 | 82.26 | 82.26 | 82.26 | 0.6452 | 89.40 |
| Peptide | 3 | 91.10 | 89.36 | 92.86 | 0.8226 | 96.77 |
| Combined | 3 | 84.88 | 87.55 | 82.20 | 0.6985 | 92.44 |

三个短程运行的最佳轮次都在训练预算末端，目前不足以判断最终收敛、过拟合程度、跨种子稳定性或性能提升。

## 文件与复现

- `artifacts/routed_revision_verification.json`：重载验证、源码快照位置与文件哈希。
- `artifacts/routed_revision_development.csv`：完整精度的上述五项指标。
- `artifacts/routed_revision_source/`：本轮源码和配置快照。
- `runs/development/<Dataset>_V6_routed_seed42/`：权重、训练折scaler、逐轮history、验证概率和溯源。

在NeuroHiera项目目录执行：

```powershell
& '..\.envs\bitoxnet\python.exe' -m unittest discover -s tests -v
& '..\.envs\bitoxnet\python.exe' scripts\verify_routed_revision.py
```

训练入口为`train.py --dataset Protein --model V6_routed`；默认仍是单折3轮。历史目录受保护，重跑需用新的`--run-dir`。正式五折需显式`--fivefold`，本轮未执行。

本轮结论：修改可运行、信息路径符合新设计、预测可复现；“重复融合导致过拟合”和“V6已改善泛化”均尚未证实。下一步按设计文档进行足够训练周期的固定折诊断与受控消融。
