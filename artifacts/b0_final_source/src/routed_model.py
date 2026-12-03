"""V6: biochemical conditioning once, length-only routing at late fusion."""

import math
import torch
from torch import nn

from src.layers import ResidueProjection, MultiScaleResidualBlock, clear_padding, masked_mean
from src.hierarchical_layers import HierarchicalPooling


class RoutedHierarchicalNeuroNet(nn.Module):
    def __init__(self, input_dim=640, hidden_dim=192, aa_embedding_dim=16, attribute_dim=8,
                 num_blocks=2, kernel_sizes=(3, 7, 15), segment_size=128, attention_dim=64,
                 transformer_layers=1, transformer_heads=4, transformer_ff_dim=384,
                 descriptor_dim=432, descriptor_hidden_dim=64, head_dims=(128, 64),
                 dropout=0.3, biochemical_indices=tuple(range(421, 432)), router_hidden_dim=8,
                 initial_deep_weight=0.1, use_physchem=True, use_type_heads=False,
                 use_mean_skip=True):
        super().__init__()
        self.model_params = {k: v for k, v in locals().copy().items()
                             if k not in {"self", "__class__"}}
        if not use_physchem or use_type_heads or not use_mean_skip:
            raise ValueError("V6 requires biochemical conditioning, mean branch, and no type heads")
        indices = tuple(biochemical_indices)
        # The existing cache is AAC20 + DPC400 + log-length + 11 biochemical statistics.
        # Exclude length and both composition blocks from the biochemical encoder.
        if descriptor_dim != 432 or not indices or len(set(indices)) != len(indices) or any(
                i not in range(421, 432) for i in indices):
            raise ValueError("V6 biochemical indices must be unique columns within 421..431")
        if not 0. < initial_deep_weight < 1.:
            raise ValueError("Initial deep weight must be strictly between zero and one")
        self.register_buffer("biochemical_indices", torch.tensor(indices, dtype=torch.long))
        self.descriptor_dim = descriptor_dim
        self.projection = ResidueProjection(input_dim, hidden_dim, aa_embedding_dim, attribute_dim, dropout)
        self.blocks = nn.ModuleList([MultiScaleResidualBlock(hidden_dim, kernel_sizes, dropout)
                                     for _ in range(num_blocks)])
        self.local_norm = nn.LayerNorm(hidden_dim)
        self.descriptor_encoder = nn.Sequential(
            nn.Linear(len(indices), 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(32, descriptor_hidden_dim), nn.LayerNorm(descriptor_hidden_dim), nn.GELU())
        self.pooling = HierarchicalPooling(hidden_dim, segment_size, attention_dim,
                                           descriptor_hidden_dim, transformer_layers,
                                           transformer_heads, transformer_ff_dim, dropout)
        self.deep_norm = nn.LayerNorm(hidden_dim)
        self.mean_branch = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim),
                                         nn.LayerNorm(hidden_dim))
        self.router = nn.Sequential(nn.Linear(2, router_hidden_dim), nn.GELU(),
                                    nn.Linear(router_hidden_dim, 1))
        nn.init.zeros_(self.router[-1].weight)
        nn.init.constant_(self.router[-1].bias,
                          math.log(initial_deep_weight / (1. - initial_deep_weight)))
        h1, h2 = head_dims
        self.shared_head = nn.Sequential(
            nn.Linear(hidden_dim, h1), nn.LayerNorm(h1), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(h1, h2), nn.GELU(), nn.Dropout(dropout), nn.Linear(h2, 1))

    def forward(self, batch, return_aux=False):
        mask = batch["mask"]
        if not mask.any(dim=1).all():
            raise ValueError("Every sequence needs valid residues")
        descriptors = batch["global_descriptors"]
        if descriptors.ndim != 2 or descriptors.shape[-1] != self.descriptor_dim:
            raise ValueError("V6 expects the existing 432-column descriptor schema")
        values = self.projection(batch["residue_embeddings"], batch["aa_ids"],
                                 batch["residue_attributes"], mask)
        for block in self.blocks:
            values = block(values, mask)
        values = clear_padding(self.local_norm(values), mask)
        biochemical = self.descriptor_encoder(descriptors.index_select(1, self.biochemical_indices))
        deep, aux = self.pooling(values, mask, biochemical)
        deep = self.deep_norm(deep)
        # Always derive the masked mean from the valid cached ESM residues. Neither
        # descriptors nor optional externally supplied mean/type fields enter M.
        mean = self.mean_branch(masked_mean(batch["residue_embeddings"], mask))
        lengths = mask.sum(dim=1)
        routing_inputs = torch.stack([torch.log1p(lengths.to(deep.dtype)) / math.log1p(1000),
                                      (lengths <= 50).to(deep.dtype)], dim=-1)
        alpha = torch.sigmoid(self.router(routing_inputs))
        fused = alpha * deep + (1. - alpha) * mean
        logits = self.shared_head(fused).squeeze(-1)
        if return_aux:
            aux.update(lengths=lengths, routing_inputs=routing_inputs, fusion_gate=alpha,
                       deep_features=deep, mean_features=mean, fused_features=fused)
            return logits, aux
        return logits

    def get_config(self):
        return {"architecture": "RoutedHierarchicalNeuroNet", **self.model_params}
