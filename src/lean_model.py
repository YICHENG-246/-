"""V7: an independent mean classifier plus zero-initialized logit corrections."""

import torch
from torch import nn

from src.layers import ResidueProjection, MultiScaleResidualBlock, masked_mean, clear_padding


class FrozenStandardScaler(nn.Module):
    """Fold-fitted StandardScaler statistics travel with the checkpoint."""
    def __init__(self, dimension):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dimension))
        self.register_buffer("scale", torch.ones(dimension))
        self.register_buffer("fitted", torch.tensor(False))

    @torch.no_grad()
    def set_statistics(self, mean, scale):
        mean = torch.as_tensor(mean, dtype=self.mean.dtype, device=self.mean.device)
        scale = torch.as_tensor(scale, dtype=self.scale.dtype, device=self.scale.device)
        if mean.shape != self.mean.shape or scale.shape != self.scale.shape:
            raise ValueError("Scaler dimension mismatch")
        if not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("Invalid scaler statistics")
        self.mean.copy_(mean)
        self.scale.copy_(scale)
        self.fitted.fill_(True)

    def forward(self, values):
        if not self.fitted.item():
            raise RuntimeError("Fit normalization on the fitting partition before inference")
        return (values - self.mean) / self.scale


class SingletonSafeBatchNorm(nn.BatchNorm1d):
    def forward(self, values):
        if self.training and len(values) == 1:
            return nn.functional.batch_norm(values, self.running_mean, self.running_var,
                                            self.weight, self.bias, False, 0., self.eps)
        return super().forward(values)


class ConditionedGlobalPooling(nn.Module):
    def __init__(self, hidden_dim, descriptor_dim, attention_dim=32):
        super().__init__()
        self.value = nn.Linear(hidden_dim, attention_dim)
        self.condition = nn.Linear(descriptor_dim, attention_dim, bias=False)
        self.score = nn.Linear(attention_dim, 1, bias=False)

    def forward(self, values, mask, condition):
        energy = self.score(torch.tanh(self.value(values) + self.condition(condition).unsqueeze(1))).squeeze(-1)
        weights = energy.masked_fill(~mask, -torch.inf).softmax(dim=1)
        attention = (clear_padding(values, mask) * weights.unsqueeze(-1)).sum(dim=1)
        maximum = values.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(dim=1)
        return torch.cat([attention, maximum], dim=-1), weights


class LeanResidualNeuroNet(nn.Module):
    def __init__(self, input_dim=640, hidden_dim=64, aa_embedding_dim=16, attribute_dim=8,
                 kernel_sizes=(3, 5, 9), descriptor_dim=432, descriptor_hidden_dim=64,
                 attention_dim=32, head_dims=(128, 64), anchor_dropout=0.3,
                 residual_dropout=0.5, mean_normalization="standard",
                 use_desc_residual=True, use_local_residual=True, fusion="additive", bilinear_rank=16):
        super().__init__()
        self.model_params = {k: v for k, v in locals().copy().items() if k not in {"self", "__class__"}}
        if mean_normalization not in {"standard", "batchnorm"} or fusion not in {"additive", "bilinear"}:
            raise ValueError("Unsupported V7 normalization/fusion")
        if descriptor_dim < 1 or hidden_dim < 1 or descriptor_hidden_dim < 1:
            raise ValueError("Feature dimensions must be positive")
        if fusion == "bilinear" and not use_desc_residual:
            raise ValueError("Bilinear comparison requires the descriptor branch")
        from src.models import MeanEmbeddingMLP
        self.mean_normalizer = (FrozenStandardScaler(input_dim) if mean_normalization == "standard"
                                else SingletonSafeBatchNorm(input_dim))
        self.anchor = MeanEmbeddingMLP(input_dim=input_dim, hidden_dims=head_dims, dropout=anchor_dropout)
        self.descriptor_normalizer = FrozenStandardScaler(descriptor_dim)
        self.descriptor_dim = descriptor_dim
        self.use_desc_residual, self.use_local_residual, self.fusion = use_desc_residual, use_local_residual, fusion
        if use_desc_residual or use_local_residual:
            self.descriptor_encoder = nn.Sequential(nn.Linear(descriptor_dim, descriptor_hidden_dim),
                nn.LayerNorm(descriptor_hidden_dim), nn.GELU(), nn.Dropout(residual_dropout))
        if use_desc_residual and fusion == "additive":
            self.desc_output = nn.Linear(descriptor_hidden_dim, 1)
            self._zero(self.desc_output)
        if use_local_residual:
            self.projection = ResidueProjection(input_dim, hidden_dim, aa_embedding_dim, attribute_dim, residual_dropout)
            self.local_block = MultiScaleResidualBlock(hidden_dim, kernel_sizes, residual_dropout)
            self.local_norm = nn.LayerNorm(hidden_dim)
            self.pooling = ConditionedGlobalPooling(hidden_dim, descriptor_hidden_dim, attention_dim)
            self.local_dropout = nn.Dropout(residual_dropout)
            self.local_output = nn.Linear(2 * hidden_dim, 1)
            self._zero(self.local_output)
        if fusion == "bilinear":
            self.mean_interaction = nn.Linear(input_dim, bilinear_rank, bias=False)
            self.desc_interaction = nn.Linear(descriptor_hidden_dim, bilinear_rank, bias=False)
            self.interaction_output = nn.Linear(bilinear_rank, 1)
            self._zero(self.interaction_output)

    @staticmethod
    def _zero(layer):
        nn.init.zeros_(layer.weight)
        nn.init.zeros_(layer.bias)

    def forward(self, batch, return_aux=False):
        mask = batch["mask"]
        if mask.dtype != torch.bool or mask.ndim != 2 or not mask.any(dim=1).all():
            raise ValueError("Every sequence needs a nonempty boolean residue mask")
        mean = self.mean_normalizer(masked_mean(batch["residue_embeddings"], mask))
        anchor = self.anchor(mean)
        desc_delta, local_delta, interaction_delta = (torch.zeros_like(anchor) for _ in range(3))
        weights = None
        if self.use_desc_residual or self.use_local_residual:
            raw = batch["global_descriptors"]
            if raw.shape != (len(mask), self.descriptor_dim) or not torch.isfinite(raw).all():
                raise ValueError("V7 descriptor shape/content mismatch")
            descriptors = self.descriptor_encoder(self.descriptor_normalizer(raw))
            if self.use_desc_residual and self.fusion == "additive":
                desc_delta = self.desc_output(descriptors).squeeze(-1)
            if self.use_local_residual:
                values = self.projection(batch["residue_embeddings"], batch["aa_ids"], batch["residue_attributes"], mask)
                values = clear_padding(self.local_norm(self.local_block(values, mask)), mask)
                pooled, weights = self.pooling(values, mask, descriptors)
                local_delta = self.local_output(self.local_dropout(pooled)).squeeze(-1)
            if self.fusion == "bilinear":
                interaction = self.mean_interaction(mean) * self.desc_interaction(descriptors)
                interaction_delta = self.interaction_output(interaction).squeeze(-1)
        logits = anchor + desc_delta + local_delta + interaction_delta
        if return_aux:
            return logits, {"anchor_logit": anchor, "desc_delta": desc_delta, "local_delta": local_delta,
                            "interaction_delta": interaction_delta, "attention_weights": weights,
                            "mean_features": mean, "lengths": mask.sum(dim=1)}
        return logits

    def get_config(self):
        return {"architecture": "LeanResidualNeuroNet", **self.model_params}
