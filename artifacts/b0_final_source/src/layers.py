"""Mask-safe residue projection and multiscale local convolution."""

import torch
from torch import nn


def clear_padding(values, mask):
    return values.masked_fill(~mask.unsqueeze(-1), 0.0)


def masked_mean(values, mask):
    counts = mask.sum(dim=1, keepdim=True)
    if (counts == 0).any():
        raise ValueError("Every sequence must contain at least one valid residue")
    return clear_padding(values, mask).sum(dim=1) / counts.to(values.dtype)


class ResidueProjection(nn.Module):
    def __init__(self, input_dim=640, hidden_dim=192, aa_embedding_dim=16, attribute_dim=8, dropout=0.3):
        super().__init__()
        self.amino_acids = nn.Embedding(21, aa_embedding_dim, padding_idx=0)
        self.projection = nn.Sequential(nn.Linear(input_dim + aa_embedding_dim + attribute_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout))

    def forward(self, residues, aa_ids, attributes, mask):
        # Clear before the spatial convolution; even NaN padding must not leak.
        residues = clear_padding(residues, mask)
        attributes = clear_padding(attributes, mask)
        aa_ids = aa_ids.masked_fill(~mask, 0)
        values = torch.cat([residues, self.amino_acids(aa_ids), attributes], dim=-1)
        return clear_padding(self.projection(values), mask)


class MultiScaleResidualBlock(nn.Module):
    def __init__(self, hidden_dim=192, kernel_sizes=(3, 7, 15), dropout=0.3):
        super().__init__()
        if not kernel_sizes or any(k < 1 or k % 2 != 1 for k in kernel_sizes):
            raise ValueError("Convolution kernels must be positive odd numbers")
        self.norm = nn.LayerNorm(hidden_dim)
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv1d(hidden_dim, hidden_dim, k, padding=k // 2, groups=hidden_dim), nn.GELU(), nn.Conv1d(hidden_dim, hidden_dim, 1))
            for k in kernel_sizes
        ])
        self.mix = nn.Linear(hidden_dim * len(kernel_sizes), hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values, mask):
        values = clear_padding(values, mask)
        normalized = clear_padding(self.norm(values), mask).transpose(1, 2)
        branches = [branch(normalized).transpose(1, 2) for branch in self.branches]
        update = self.dropout(self.mix(torch.cat(branches, dim=-1)))
        return clear_padding(values + update, mask)
