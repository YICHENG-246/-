"""Masked conditional residue pooling and a small explicit Transformer."""

import math
import torch
from torch import nn
from torch.nn import functional as F

from src.layers import clear_padding


class SegmentTransformerBlock(nn.Module):
    def __init__(self, hidden_dim=192, heads=4, ff_dim=384, dropout=0.3):
        super().__init__()
        if hidden_dim % heads:
            raise ValueError("Hidden size must be divisible by attention heads")
        self.heads = heads
        self.head_dim = hidden_dim // heads
        self.norm1, self.norm2 = nn.LayerNorm(hidden_dim), nn.LayerNorm(hidden_dim)
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.output = nn.Linear(hidden_dim, hidden_dim)
        self.ffn = nn.Sequential(nn.Linear(hidden_dim, ff_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff_dim, hidden_dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens, valid):
        batch, count, dim = tokens.shape
        normalized = clear_padding(self.norm1(tokens), valid)
        qkv = self.qkv(normalized).reshape(batch, count, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~valid[:, None, None, :], -torch.inf)
        attention = scores.softmax(dim=-1)
        mixed = (self.dropout(attention) @ v).transpose(1, 2).reshape(batch, count, dim)
        tokens = clear_padding(tokens + self.dropout(self.output(mixed)), valid)
        tokens = clear_padding(tokens + self.dropout(self.ffn(self.norm2(tokens))), valid)
        return tokens, attention


def sinusoidal_positions(count, dim, device, dtype):
    if dim % 2:
        raise ValueError("Sinusoidal positions require even hidden size")
    positions = torch.arange(count, device=device, dtype=dtype).unsqueeze(1)
    scale = torch.exp(torch.arange(0, dim, 2, device=device, dtype=dtype) * (-math.log(10000.0) / dim))
    result = torch.zeros(count, dim, device=device, dtype=dtype)
    result[:, 0::2], result[:, 1::2] = torch.sin(positions * scale), torch.cos(positions * scale)
    return result


class HierarchicalPooling(nn.Module):
    def __init__(self, hidden_dim=192, segment_size=128, attention_dim=64, condition_dim=0,
                 transformer_layers=1, transformer_heads=4, transformer_ff_dim=384, dropout=0.3):
        super().__init__()
        if segment_size < 1 or transformer_layers < 1:
            raise ValueError("Segment size and Transformer depth must be positive")
        self.segment_size = segment_size
        self.residue_projection = nn.Linear(hidden_dim, attention_dim)
        self.condition_projection = nn.Linear(condition_dim, attention_dim, bias=False) if condition_dim else None
        self.residue_score = nn.Linear(attention_dim, 1, bias=False)
        self.segment_projection = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.cls = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        nn.init.normal_(self.cls, std=0.02)
        self.transformer = nn.ModuleList([SegmentTransformerBlock(hidden_dim, transformer_heads, transformer_ff_dim, dropout) for _ in range(transformer_layers)])
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, values, mask, condition=None):
        if not mask.any(dim=1).all():
            raise ValueError("Every sequence needs valid residues")
        batch, length, dim = values.shape
        size = self.segment_size
        padding = (-length) % size
        values = F.pad(clear_padding(values, mask), (0, 0, 0, padding))
        residue_mask = F.pad(mask, (0, padding), value=False).reshape(batch, -1, size)
        values = values.reshape(batch, -1, size, dim)
        segment_mask = residue_mask.any(dim=-1)
        scores = self.residue_projection(values)
        if self.condition_projection is not None:
            if condition is None:
                raise ValueError("Physicochemical condition is required")
            scores = scores + self.condition_projection(condition)[:, None, None, :]
        scores = self.residue_score(torch.tanh(scores)).squeeze(-1)
        scores = scores.masked_fill(~residue_mask, -torch.inf)
        # Empty segments are introduced by batch padding. Never softmax all -inf.
        scores = torch.where(segment_mask.unsqueeze(-1), scores, torch.zeros_like(scores))
        residue_attention = scores.softmax(dim=-1).masked_fill(~residue_mask, 0.)
        attended = (values * residue_attention.unsqueeze(-1)).sum(dim=2)
        maximum = values.masked_fill(~residue_mask.unsqueeze(-1), -torch.inf).amax(dim=2)
        maximum = torch.where(segment_mask.unsqueeze(-1), maximum, torch.zeros_like(maximum))
        segments = clear_padding(self.segment_projection(torch.cat([attended, maximum], dim=-1)), segment_mask)
        tokens = torch.cat([self.cls.expand(batch, -1, -1), segments], dim=1)
        token_mask = torch.cat([torch.ones(batch, 1, dtype=torch.bool, device=mask.device), segment_mask], dim=1)
        tokens = clear_padding(tokens + sinusoidal_positions(tokens.size(1), dim, tokens.device, tokens.dtype), token_mask)
        for block in self.transformer:
            tokens, segment_attention = block(tokens, token_mask)
        return self.norm(tokens[:, 0]), {"residue_attention": residue_attention, "segment_mask": segment_mask,
                                         "segment_attention": segment_attention, "token_mask": token_mask}


class PhysicochemicalGate(nn.Module):
    def __init__(self, hidden_dim=192, condition_dim=64):
        super().__init__()
        self.gate = nn.Linear(hidden_dim + condition_dim, hidden_dim)
        self.value = nn.Linear(condition_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        nn.init.zeros_(self.gate.bias)

    def forward(self, sequence, condition):
        gate = torch.sigmoid(self.gate(torch.cat([sequence, condition], dim=-1)))
        return self.norm(sequence + gate * self.value(condition)), gate
