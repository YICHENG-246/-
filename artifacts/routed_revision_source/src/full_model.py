"""NeuroHiera V2/V3/V4: hierarchical sequence/physicochemical/type modeling."""

import torch
from torch import nn

from src.layers import ResidueProjection, MultiScaleResidualBlock, masked_mean, clear_padding
from src.hierarchical_layers import HierarchicalPooling, PhysicochemicalGate


class HierarchicalNeuroNet(nn.Module):
    def __init__(self, input_dim=640, hidden_dim=192, aa_embedding_dim=16, attribute_dim=8,
                 num_blocks=2, kernel_sizes=(3, 7, 15), segment_size=128, attention_dim=64,
                 transformer_layers=1, transformer_heads=4, transformer_ff_dim=384, descriptor_dim=432,
                 descriptor_hidden_dim=64, head_dims=(128, 64), dropout=0.3,
                 use_physchem=True, use_type_heads=True, use_mean_skip=True):
        super().__init__()
        self.model_params = {k: v for k, v in locals().copy().items() if k not in {"self", "__class__"}}
        self.use_physchem, self.use_type_heads, self.use_mean_skip = use_physchem, use_type_heads, use_mean_skip
        self.projection = ResidueProjection(input_dim, hidden_dim, aa_embedding_dim, attribute_dim, dropout)
        self.blocks = nn.ModuleList([MultiScaleResidualBlock(hidden_dim, kernel_sizes, dropout) for _ in range(num_blocks)])
        self.local_norm = nn.LayerNorm(hidden_dim)
        self.descriptor_encoder = nn.Sequential(nn.Linear(descriptor_dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, descriptor_hidden_dim), nn.LayerNorm(descriptor_hidden_dim), nn.GELU()) if use_physchem else None
        self.pooling = HierarchicalPooling(hidden_dim, segment_size, attention_dim, descriptor_hidden_dim if use_physchem else 0,
                                           transformer_layers, transformer_heads, transformer_ff_dim, dropout)
        self.mean_skip = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim)) if use_mean_skip else None
        self.sequence_norm = nn.LayerNorm(hidden_dim)
        self.fusion = PhysicochemicalGate(hidden_dim, descriptor_hidden_dim) if use_physchem else None
        h1, h2 = head_dims
        self.shared_head = nn.Sequential(nn.Linear(hidden_dim, h1), nn.LayerNorm(h1), nn.GELU(), nn.Dropout(dropout), nn.Linear(h1, h2), nn.GELU(), nn.Dropout(dropout), nn.Linear(h2, 1))
        self.type_heads = nn.ModuleDict()
        if use_type_heads:
            for name in ("Peptide", "Protein"):
                head = nn.Sequential(nn.Linear(hidden_dim, 32), nn.GELU(), nn.Dropout(dropout), nn.Linear(32, 1))
                nn.init.zeros_(head[-1].weight)
                nn.init.zeros_(head[-1].bias)
                self.type_heads[name] = head

    def forward(self, batch, return_aux=False):
        mask = batch["mask"]
        values = self.projection(batch["residue_embeddings"], batch["aa_ids"], batch["residue_attributes"], mask)
        for block in self.blocks:
            values = block(values, mask)
        values = clear_padding(self.local_norm(values), mask)
        condition = self.descriptor_encoder(batch["global_descriptors"]) if self.use_physchem else None
        sequence, aux = self.pooling(values, mask, condition)
        if self.mean_skip is not None:
            mean = batch["mean_features"] if "mean_features" in batch else masked_mean(batch["residue_embeddings"], mask)
            sequence = sequence + self.mean_skip(mean)
        sequence = self.sequence_norm(sequence)
        if self.fusion is not None:
            sequence, aux["fusion_gate"] = self.fusion(sequence, condition)
        logits = self.shared_head(sequence).squeeze(-1)
        aux["shared_logits"] = logits
        aux["lengths"] = mask.sum(dim=1)
        # Length comes from valid residues, never externally supplied type labels.
        if self.use_type_heads:
            for name, selected in (("Peptide", aux["lengths"] <= 50), ("Protein", aux["lengths"] > 50)):
                indices = torch.nonzero(selected, as_tuple=False).flatten()
                if indices.numel():
                    residual = self.type_heads[name](sequence[indices]).squeeze(-1)
                    logits = logits.index_add(0, indices, residual)
        aux["type_residual"] = logits - aux["shared_logits"]
        return (logits, aux) if return_aux else logits

    def get_config(self):
        return {"architecture": "HierarchicalNeuroNet", **self.model_params}
