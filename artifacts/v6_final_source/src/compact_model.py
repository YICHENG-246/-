"""Small residue-context correction around a standardized sequence-mean MLP."""

import torch
from torch import nn
from src.models import MeanEmbeddingMLP
from src.layers import ResidueProjection, MultiScaleResidualBlock, clear_padding


class CompactResidualNeuroNet(nn.Module):
    def __init__(self, input_dim=640, hidden_dim=48, aa_embedding_dim=8, attribute_dim=8,
                 num_blocks=1, kernel_sizes=(3, 7, 15), descriptor_dim=32, descriptor_hidden_dim=16,
                 attention_dim=24, dropout=0.5, residual_limit=0.5):
        super().__init__()
        self.base = MeanEmbeddingMLP(input_dim, [128, 64], dropout=dropout)
        self.projection = ResidueProjection(input_dim, hidden_dim, aa_embedding_dim, attribute_dim, dropout)
        self.blocks = nn.ModuleList([MultiScaleResidualBlock(hidden_dim, kernel_sizes, dropout) for _ in range(num_blocks)])
        self.descriptors = nn.Sequential(nn.Linear(descriptor_dim, descriptor_hidden_dim), nn.LayerNorm(descriptor_hidden_dim), nn.GELU(), nn.Dropout(dropout))
        self.attention = nn.Linear(hidden_dim, attention_dim)
        self.condition = nn.Linear(descriptor_hidden_dim, attention_dim, bias=False)
        self.score = nn.Linear(attention_dim, 1, bias=False)
        self.delta = nn.Sequential(nn.Linear(hidden_dim + descriptor_hidden_dim, 32), nn.GELU(), nn.Dropout(dropout), nn.Linear(32, 1))
        self.gate = nn.Linear(64 + hidden_dim + descriptor_hidden_dim, 1)
        nn.init.constant_(self.gate.bias, -2.)
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)
        self.residual_limit = residual_limit

    def forward(self, batch, return_aux=False):
        mask = batch["mask"]
        if not mask.any(dim=1).all():
            raise ValueError("Empty sequence")
        base_features = self.base.forward_features(batch["mean_features"])
        base_logits = self.base.classifier(base_features).squeeze(-1)
        values = self.projection(batch["residue_embeddings"], batch["aa_ids"], batch["residue_attributes"], mask)
        for block in self.blocks:
            values = block(values, mask)
        descriptor = self.descriptors(batch["global_descriptors"])
        scores = self.score(torch.tanh(self.attention(values) + self.condition(descriptor).unsqueeze(1))).squeeze(-1)
        weights = scores.masked_fill(~mask, -torch.inf).softmax(dim=1)
        context = (clear_padding(values, mask) * weights.unsqueeze(-1)).sum(dim=1)
        gate = torch.sigmoid(self.gate(torch.cat([base_features, context, descriptor], dim=-1))).squeeze(-1)
        delta = self.delta(torch.cat([context, descriptor], dim=-1)).squeeze(-1)
        correction = self.residual_limit * gate * torch.tanh(delta)
        logits = base_logits + correction
        return (logits, {"base_logits": base_logits, "residual_correction": correction, "gate": gate, "residue_attention": weights}) if return_aux else logits
