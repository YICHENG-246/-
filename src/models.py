# -*- coding: utf-8 -*-
"""
NeuroHiera 模型定义模块 (src/models.py)

本阶段（阶段 2）核心实现：
- MeanEmbeddingMLP (`B0_cached_mean_mlp` / `B0_residue_mean_mlp`)：
  640维 ESM2 均值特征 -> (折内 StandardScaler) ->
  Linear(640, 128) -> LayerNorm(128) -> GELU -> Dropout(0.3) ->
  Linear(128, 64) -> GELU -> Dropout(0.3) ->
  Linear(64, 1) -> 原始 logit（预测时通过 sigmoid 转为神经毒性概率）

同时预留后续阶段（V1_local, V2_hierarchical, V3_physchem, V4_full）的构建接口与注册机制。
"""
from __future__ import annotations
from typing import Any, Dict, Sequence, Tuple
import torch
import torch.nn as nn

class MeanEmbeddingMLP(nn.Module):
    """
    基于 640 维冻结 ESM2 序列均值特征的小型多层感知机基线 (B0_cached_mean_mlp)。

    网络结构严格遵循项目计划书：
        640维标准化特征
            ↓
        Linear(640, 128) → LayerNorm(128) → GELU → Dropout(0.3)
            ↓
        Linear(128, 64) → GELU → Dropout(0.3)
            ↓
        Linear(64, 1) → 原始 logit
    """

    def __init__(
        self,
        input_dim: int = 640,
        hidden_dims: Sequence[int] = (128, 64),
        dropout: float = 0.3,
        layer_norm_first_hidden: bool = True,
        layer_norm_second_hidden: bool = False,
    ) -> None:
        super().__init__()
        if len(hidden_dims) != 2:
            raise ValueError(
                f"MeanEmbeddingMLP 要求 hidden_dims 包含 2 层维度（默认 [128, 64]），当前为: {hidden_dims}"
            )

        h1, h2 = int(hidden_dims[0]), int(hidden_dims[1])
        self.input_dim = int(input_dim)
        self.hidden_dims = (h1, h2)
        self.dropout_rate = float(dropout)
        self.layer_norm_first_hidden = bool(layer_norm_first_hidden)
        self.layer_norm_second_hidden = bool(layer_norm_second_hidden)

        # 第一层：Linear(640, 128) -> LayerNorm(128) -> GELU -> Dropout(0.3)
        block1 = [nn.Linear(self.input_dim, h1)]
        if self.layer_norm_first_hidden:
            block1.append(nn.LayerNorm(h1))
        block1.extend([nn.GELU(), nn.Dropout(p=self.dropout_rate)])
        self.layer1 = nn.Sequential(*block1)

        # 第二层：Linear(128, 64) -> GELU -> Dropout(0.3)
        block2 = [nn.Linear(h1, h2)]
        if self.layer_norm_second_hidden:
            block2.append(nn.LayerNorm(h2))
        block2.extend([nn.GELU(), nn.Dropout(p=self.dropout_rate)])
        self.layer2 = nn.Sequential(*block2)

        # 输出层：Linear(64, 1)，输出单个原始 logit（配合 BCEWithLogitsLoss）
        self.classifier = nn.Linear(h2, 1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        提取分类头之前的 64 维隐层表示。

        参数:
            x: 形状为 (batch_size, 640) 的标准化浮点特征张量
        返回:
            形状为 (batch_size, 64) 的隐层特征张量
        """
        if x.dim() != 2 or x.size(-1) != self.input_dim:
            raise ValueError(
                f"MeanEmbeddingMLP 期望输入形状为 (batch_size, {self.input_dim})，实际收到 {tuple(x.shape)}"
            )
        h = self.layer1(x)
        h = self.layer2(h)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播计算原始 logit（未经过 sigmoid，避免训练时与 BCEWithLogitsLoss 重复激活）。

        参数:
            x: 形状为 (batch_size, 640) 的标准化浮点特征张量
        返回:
            形状为 (batch_size,) 的原始 logit 张量
        """
        h = self.forward_features(x)
        logits = self.classifier(h).squeeze(-1)
        return logits

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        推理阶段计算神经毒性正类概率 P(y=1|x) = sigmoid(logit)。

        参数:
            x: 形状为 (batch_size, 640) 的标准化浮点特征张量
        返回:
            形状为 (batch_size,) 的预测概率张量，取值范围 (0, 1)
        """
        logits = self.forward(x)
        return torch.sigmoid(logits)

    def get_config(self) -> Dict[str, Any]:
        """返回可序列化的模型结构参数字典，用于 checkpoint 重建。"""
        return {
            "architecture": "MeanEmbeddingMLP",
            "input_dim": self.input_dim,
            "hidden_dims": list(self.hidden_dims),
            "dropout": self.dropout_rate,
            "layer_norm_first_hidden": self.layer_norm_first_hidden,
            "layer_norm_second_hidden": self.layer_norm_second_hidden,
        }


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """
    统计模型总参数量与可训练参数量。

    返回:
        (total_params, trainable_params)
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total_params), int(trainable_params)


class LocalResidueCNN(nn.Module):
    """Stage 4: residue attributes + two local blocks + masked mean + MLP."""
    def __init__(self, input_dim=640, hidden_dim=192, aa_embedding_dim=16, attribute_dim=8,
                 num_blocks=2, kernel_sizes=(3, 7, 15), head_dims=(128, 64), dropout=0.3):
        super().__init__()
        from src.layers import ResidueProjection, MultiScaleResidualBlock
        self.model_params = {"input_dim": input_dim, "hidden_dim": hidden_dim, "aa_embedding_dim": aa_embedding_dim,
                             "attribute_dim": attribute_dim, "num_blocks": num_blocks, "kernel_sizes": list(kernel_sizes),
                             "head_dims": list(head_dims), "dropout": dropout}
        self.projection = ResidueProjection(input_dim, hidden_dim, aa_embedding_dim, attribute_dim, dropout)
        self.blocks = nn.ModuleList([MultiScaleResidualBlock(hidden_dim, kernel_sizes, dropout) for _ in range(num_blocks)])
        self.output_norm = nn.LayerNorm(hidden_dim)
        h1, h2 = head_dims
        self.classifier = nn.Sequential(nn.Linear(hidden_dim, h1), nn.LayerNorm(h1), nn.GELU(), nn.Dropout(dropout),
                                        nn.Linear(h1, h2), nn.GELU(), nn.Dropout(dropout), nn.Linear(h2, 1))

    def forward_features(self, batch):
        from src.layers import clear_padding, masked_mean
        mask = batch["mask"]
        values = self.projection(batch["residue_embeddings"], batch["aa_ids"], batch["residue_attributes"], mask)
        for block in self.blocks:
            values = block(values, mask)
        return masked_mean(clear_padding(self.output_norm(values), mask), mask)

    def forward(self, batch):
        return self.classifier(self.forward_features(batch)).squeeze(-1)

    def get_config(self):
        return {"architecture": "LocalResidueCNN", **self.model_params}


def build_model(config: Dict[str, Any]) -> nn.Module:
    """
    根据配置字典构建神经网络模型。

    目前已实现：
    - B0_cached_mean_mlp / B0_residue_mean_mlp / MeanEmbeddingMLP
    已预留后续阶段模型标识：
    - V1_local, V2_hierarchical, V3_physchem, V4_full
    """
    model_id = str(config.get("model_id", "B0_cached_mean_mlp"))
    defaults = {"V1_local": "LocalResidueCNN", "V2_hierarchical": "HierarchicalNeuroNet", "V3_physchem": "HierarchicalNeuroNet", "V4_full": "HierarchicalNeuroNet", "V5_residual": "CompactResidualNeuroNet"}
    arch = str(config.get("architecture", defaults.get(model_id, "MeanEmbeddingMLP")))
    params = dict(config.get("model_params", {}))
    if model_id in {"V7_B0", "V7_Desc432", "V7_Full", "V7_Desc10", "V7_Bilinear"}:
        from src.lean_model import LeanResidualNeuroNet
        if config.get("architecture", "LeanResidualNeuroNet") != "LeanResidualNeuroNet":
            raise ValueError("V7 requires LeanResidualNeuroNet")
        return LeanResidualNeuroNet(**params)
    if model_id == "V6_routed":
        from src.routed_model import RoutedHierarchicalNeuroNet
        if config.get("architecture", "RoutedHierarchicalNeuroNet") != "RoutedHierarchicalNeuroNet":
            raise ValueError("V6 requires RoutedHierarchicalNeuroNet")
        return RoutedHierarchicalNeuroNet(**params)
    if model_id == "V5_residual":
        from src.compact_model import CompactResidualNeuroNet
        if arch != "CompactResidualNeuroNet":
            raise ValueError("V5 requires CompactResidualNeuroNet")
        return CompactResidualNeuroNet(**params)

    if model_id == "V1_local":
        if arch != "LocalResidueCNN":
            raise ValueError("V1_local architecture must be LocalResidueCNN")
        return LocalResidueCNN(**params)

    if model_id in {"B0_cached_mean_mlp", "B0_residue_mean_mlp"} and arch == "MeanEmbeddingMLP":
        return MeanEmbeddingMLP(
            input_dim=int(params.get("input_dim", 640)),
            hidden_dims=params.get("hidden_dims", [128, 64]),
            dropout=float(params.get("dropout", 0.3)),
            layer_norm_first_hidden=bool(params.get("layer_norm_first_hidden", True)),
            layer_norm_second_hidden=bool(params.get("layer_norm_second_hidden", False)),
        )

    if model_id in {"V2_hierarchical", "V3_physchem", "V4_full"}:
        from src.full_model import HierarchicalNeuroNet
        if arch != "HierarchicalNeuroNet":
            raise ValueError("Hierarchical variant requires HierarchicalNeuroNet")
        expected = {"use_physchem": model_id != "V2_hierarchical", "use_type_heads": model_id == "V4_full"}
        for key, value in expected.items():
            if key in params and params[key] != value:
                raise ValueError(f"Variant flags do not match {model_id}: {key}")
        return HierarchicalNeuroNet(**{**params, **expected})

    raise ValueError(f"未知的模型标识或架构: model_id={model_id}, architecture={arch}")
