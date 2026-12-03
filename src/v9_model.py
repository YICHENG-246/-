"""V9: fold-scaled B0 anchor with an optional small, gated local motif residual.

The L30 float32 mean always feeds the anchor. Local evidence can change its logit
only after the zero-initialized residual head learns a useful correction.
"""

import torch
from torch import nn
from torch.nn import functional as F

from src.layers import ResidueProjection, clear_padding, masked_mean
from src.lean_model import FrozenStandardScaler
from src.models import MeanEmbeddingMLP


class V9AnchorHead(nn.Module):
    def __init__(self, input_dim, hidden_dims, dropout):
        super().__init__()
        self.input_dim = int(input_dim)
        layers = []
        current = self.input_dim
        for width in hidden_dims:
            layers.extend([nn.Linear(current, int(width)), nn.LayerNorm(int(width)), nn.GELU(), nn.Dropout(dropout)])
            current = int(width)
        layers.append(nn.Linear(current, 1))
        self.layers = nn.Sequential(*layers)

    @property
    def classifier(self):
        return self.layers[-1]

    def forward(self, values):
        return self.layers(values).squeeze(-1)


class BoundedDenseFiLM(nn.Module):
    def __init__(self, hidden_dim=64, stat_dim=11):
        super().__init__()
        self.linear = nn.Linear(stat_dim, 2 * hidden_dim)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, values, stats, mask):
        gamma, beta = self.linear(stats).chunk(2, dim=-1)
        gamma, beta = 0.5 * gamma.tanh(), 0.5 * beta.tanh()
        return clear_padding(values * (1 + gamma[:, None]) + beta[:, None], mask)


class TopKMotifPool(nn.Module):
    """Masked local smoothing and capped top-k prototype evidence."""

    def __init__(self, hidden_dim=64, prototypes=8, instance_dropout=0.25):
        super().__init__()
        self.instance_dropout = instance_dropout
        self.local_conv = nn.Conv1d(hidden_dim, hidden_dim, 5, padding=2, groups=hidden_dim, bias=False)
        self.norm = nn.LayerNorm(hidden_dim)
        self.prototypes = nn.Parameter(torch.empty(prototypes, hidden_dim))
        nn.init.orthogonal_(self.prototypes)
        self.attention = nn.Sequential(nn.Linear(hidden_dim, 32), nn.Tanh(), nn.Linear(32, 1))
        self.output = nn.Sequential(nn.Linear(hidden_dim + prototypes, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())

    def forward(self, values, mask):
        values = clear_padding(values, mask)
        local = self.local_conv(values.transpose(1, 2)).transpose(1, 2)
        values = clear_padding(self.norm(values + local), mask)
        effective = mask
        if self.training and self.instance_dropout:
            effective = mask & (torch.rand(mask.shape, device=mask.device) >= self.instance_dropout)
            empty = ~effective.any(dim=1)
            effective[empty] = mask[empty]
        sim = F.normalize(values, dim=-1) @ F.normalize(self.prototypes, dim=-1).T
        lengths = effective.sum(dim=1)
        k = torch.minimum(lengths, torch.clamp((lengths.float() * .1).ceil().long(), min=3, max=12))
        top = sim.masked_fill(~effective[:, :, None], -torch.inf).topk(min(12, sim.shape[1]), dim=1).values
        valid_top = torch.arange(top.shape[1], device=top.device)[None, :] < k[:, None]
        scores = torch.where(valid_top[:, :, None], top, 0.).sum(dim=1) / k[:, None]
        attention = self.attention(values).squeeze(-1).masked_fill(~effective, -torch.inf).softmax(dim=1)
        pooled = (attention[:, :, None] * values).sum(dim=1)
        return self.output(torch.cat([pooled, scores], dim=1)), {"mil_attention": attention,
            "proto_scores": scores, "residue_proto_sim": sim.amax(dim=-1).masked_fill(~mask, 0.)}

    def diversity_loss(self):
        proto = F.normalize(self.prototypes, dim=-1)
        gram = proto @ proto.T
        return ((gram - torch.eye(len(proto), device=proto.device, dtype=proto.dtype)) ** 2).mean()


class SimpleLocalResidual(nn.Module):
    """Minimal masked local residual: 640 -> 64 projection, depthwise kernel-5
    convolution, masked mean/max pooling, and a zero-initialized scalar head."""

    def __init__(self, input_dim=640, hidden_dim=64, kernel_size=5, dropout=0.3):
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError("kernel_size must be odd to preserve length")
        self.projection = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout))
        self.conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size, padding=kernel_size // 2,
                               groups=hidden_dim, bias=False)
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(hidden_dim, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, values, mask):
        hidden = clear_padding(self.projection(values), mask)
        local = self.conv(hidden.transpose(1, 2)).transpose(1, 2)
        hidden = clear_padding(self.norm(hidden + local), mask)
        mean_pool = masked_mean(hidden, mask)
        max_pool = hidden.masked_fill(~mask[:, :, None], -torch.inf).amax(dim=1)
        return self.head(torch.cat([mean_pool, max_pool], dim=-1)).squeeze(-1)


class GatedLocalResidual(nn.Module):
    """Two-input gate: normalized log length plus the anchor hidden summary."""

    def __init__(self, summary_dim, gate_hidden_dim=32):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(summary_dim + 1, gate_hidden_dim), nn.GELU(),
                                  nn.Linear(gate_hidden_dim, 1))

    def forward(self, length, summary):
        return torch.sigmoid(self.gate(torch.cat([length, summary], dim=-1))).squeeze(-1)


class V9NeuroNet(nn.Module):
    def __init__(self, input_dim=640, hidden_dim=64, aa_embedding_dim=16, attribute_dim=8,
                 descriptor_dim=432, dropout=0.3, residual_dropout=0.5,
                 use_local=False, use_film=False, use_std_anchor=False,
                 num_prototypes=8, instance_dropout=0.25, use_log_length=False,
                 anchor_hidden_dims=(128, 64), use_local_simple=False, gate_local=False,
                 local_hidden_dim=64, local_kernel_size=5, gate_hidden_dim=32, gamma_init=0.1,
                 ignore_mask=False, use_scaler=True):
        super().__init__()
        if use_film and not use_local:
            raise ValueError("FiLM requires the local branch")
        if gate_local and not use_local_simple:
            raise ValueError("Gated local residual requires use_local_simple")
        if gate_local and len(anchor_hidden_dims) != 2:
            raise ValueError("Gated local residual requires the two-hidden-layer anchor head")
        if use_local and use_local_simple:
            raise ValueError("Old prototype local branch and simple local residual are mutually exclusive")
        self.model_params = {k: v for k, v in locals().copy().items() if k not in {"self", "__class__"}}
        self.use_local, self.use_film, self.use_std_anchor = use_local, use_film, use_std_anchor
        self.use_mil_proto = use_local  # compatible with training diagnostics
        self.use_log_length = use_log_length
        self.use_local_simple, self.gate_local = use_local_simple, gate_local
        self.ignore_mask, self.use_scaler = ignore_mask, use_scaler
        anchor_dim = input_dim * (2 if use_std_anchor else 1) + int(use_log_length)
        self.mean_normalizer = FrozenStandardScaler(anchor_dim)
        if len(anchor_hidden_dims) == 1:
            self.anchor = V9AnchorHead(anchor_dim, anchor_hidden_dims, dropout)
        else:
            self.anchor = MeanEmbeddingMLP(anchor_dim, anchor_hidden_dims, dropout)
        self.anchor.input_dim = anchor_dim
        if use_local_simple:
            self.local_residual = SimpleLocalResidual(input_dim, local_hidden_dim, local_kernel_size, dropout)
            self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))
            if gate_local:
                self.length_normalizer = FrozenStandardScaler(1)
                self.local_gate = GatedLocalResidual(int(anchor_hidden_dims[-1]), gate_hidden_dim)
        if use_local:
            self.residue_proj = ResidueProjection(input_dim, hidden_dim, aa_embedding_dim, attribute_dim,
                                                 residual_dropout)
            if use_film:
                self.stat_normalizer = FrozenStandardScaler(11)
                self.film = BoundedDenseFiLM(hidden_dim)
            self.mil_pool = TopKMotifPool(hidden_dim, num_prototypes, instance_dropout)
            self.residual_head = nn.Sequential(nn.Dropout(residual_dropout), nn.Linear(hidden_dim, 1))
            nn.init.zeros_(self.residual_head[-1].weight)
            nn.init.zeros_(self.residual_head[-1].bias)

    def forward(self, batch, return_aux=False):
        mask = batch["mask"]
        if mask.dtype != torch.bool or mask.ndim != 2 or not mask.any(dim=1).all():
            raise ValueError("Every sample needs a nonempty boolean mask")
        if self.ignore_mask:
            mask = torch.ones_like(mask)
        embeddings = batch["residue_embeddings"]
        expected_embedding_dim = self.anchor.input_dim - int(self.use_log_length)
        if embeddings.ndim != 3 or embeddings.shape[-1] * (2 if self.use_std_anchor else 1) != expected_embedding_dim:
            raise ValueError("V9 requires single-layer L30 embeddings")
        raw_mean = masked_mean(embeddings, mask)
        raw = raw_mean
        if self.use_std_anchor:
            diff = (embeddings - raw_mean[:, None, :]).masked_fill(~mask[:, :, None], 0.)
            dof = (mask.sum(dim=1) - 1).clamp_min(1)[:, None]
            variance = diff.square().sum(dim=1) / dof
            raw = torch.cat([raw_mean, torch.sqrt(variance + 1e-5)], dim=1)
        if self.use_log_length:
            log_length = mask.sum(dim=1, keepdim=True).float().clamp_min(1).log()
            raw = torch.cat([raw, log_length], dim=1)
        mean = self.mean_normalizer(raw) if self.use_scaler else raw
        anchor_logit = self.anchor(mean)
        aux = {"anchor_logit": anchor_logit}
        logits = anchor_logit
        if self.use_local:
            values = self.residue_proj(embeddings, batch["aa_ids"], batch["residue_attributes"], mask)
            if self.use_film:
                stats = self.stat_normalizer(batch["global_descriptors"][:, 421:432])
                values = self.film(values, stats, mask)
            pooled, pool_aux = self.mil_pool(values, mask)
            aux.update(pool_aux)
            delta = self.residual_head(pooled).squeeze(-1)
            aux["cross_delta"] = delta
            logits = logits + delta
        if self.use_local_simple:
            delta = self.local_residual(embeddings, mask)
            aux["cross_delta"] = delta
            if self.gate_local:
                log_length = mask.sum(dim=1, keepdim=True).float().clamp_min(1).log()
                length = self.length_normalizer(log_length)
                summary = self.anchor.forward_features(mean)
                alpha = self.local_gate(length, summary)
                aux["local_gate_alpha"] = alpha
                logits = logits + self.gamma * alpha * delta
            else:
                logits = logits + self.gamma * delta
        return (logits, aux) if return_aux else logits

    def prototype_diversity_loss(self):
        return self.mil_pool.diversity_loss() if self.use_local else self.anchor.classifier.weight.new_zeros(())

    def get_config(self):
        return {"architecture": "V9NeuroNet", **self.model_params}
