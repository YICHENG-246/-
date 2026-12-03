"""V8: Multi-Layer ESM2 + Biochemical FiLM + Weakly-Supervised Toxic Prototype MIL Network."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.layers import ResidueProjection, clear_padding, masked_mean
from src.lean_model import SingletonSafeBatchNorm


def masked_mean_std(values: torch.Tensor, mask: torch.Tensor, eps: float = 1e-5):
    """Compute length-safe masked mean and masked std over residue dimension L."""
    mean = masked_mean(values, mask)
    mask_f = mask.unsqueeze(-1).to(values.dtype)
    clean = clear_padding(values, mask)
    diff_sq = ((clean - mean.unsqueeze(1)) ** 2).masked_fill(~mask.unsqueeze(-1), 0.0)
    denom = mask_f.sum(dim=1).clamp(min=1.0)
    var = diff_sq.sum(dim=1) / denom
    std = torch.sqrt(var + eps)
    return mean, std


class LayerWiseESM2Mixer(nn.Module):
    """Dual-route learnable softmax mixing across multiple frozen ESM2 hidden layers.

    Automatically falls back to identity pass-through if input is 3D [B, L, D].
    When input is 4D [B, M, L, D], produces separate optimal layer mixtures for
    the global semantic anchor path and the local structural motif path.
    """

    def __init__(self, num_layers: int = 1):
        super().__init__()
        self.num_layers = num_layers
        if num_layers > 1:
            # Initialize global route slightly biased toward top layers, local uniform
            init_global = torch.linspace(-0.5, 0.5, num_layers)
            init_local = torch.zeros(num_layers)
            self.global_logits = nn.Parameter(init_global)
            self.local_logits = nn.Parameter(init_local)
        else:
            self.register_parameter("global_logits", None)
            self.register_parameter("local_logits", None)

    def forward(self, embeddings: torch.Tensor):
        if embeddings.ndim == 3:
            if self.num_layers != 1:
                raise ValueError("Multilayer model requires a multilayer cache")
            return embeddings, embeddings, None
        if embeddings.ndim != 4:
            raise ValueError(f"Expected 3D [B,L,D] or 4D [B,M,L,D] embeddings, got {embeddings.shape}")
        if self.num_layers <= 1 or embeddings.shape[1] != self.num_layers:
            raise ValueError(
                f"Model configured with num_layers={self.num_layers}, "
                f"but received tensor with {embeddings.shape[1]} layers."
            )
        w_global = torch.softmax(self.global_logits, dim=0)
        w_local = torch.softmax(self.local_logits, dim=0)
        global_emb = torch.einsum("m,bmld->bld", w_global, embeddings)
        local_emb = torch.einsum("m,bmld->bld", w_local, embeddings)
        return global_emb, local_emb, {"global_layer_weights": w_global, "local_layer_weights": w_local}


class DilatedMotifEncoder(nn.Module):
    """Lightweight multi-scale depthwise-separable dilated 1D conv block.

    Uses kernel_size=3 with dilations=(1, 2, 4) to cover receptive fields of 3, 5, 9
    residues with minimal parameters and minimal zero-padding edge artifacts on short peptides.
    """

    def __init__(self, hidden_dim: int, dilations=(1, 2, 4), dropout: float = 0.3):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Conv1d(
                hidden_dim, hidden_dim, kernel_size=3,
                padding=d, dilation=d, groups=hidden_dim
            )
            for d in dilations
        ])
        self.mix = nn.Sequential(
            nn.Linear(hidden_dim * len(dilations), hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, L, H]
        x_clean = clear_padding(x, mask)
        x_t = x_clean.transpose(1, 2)  # [B, H, L]
        feats = [branch(x_t).transpose(1, 2) for branch in self.branches]
        merged = self.mix(torch.cat(feats, dim=-1))
        out = self.norm(x_clean + merged)
        return clear_padding(out, mask)


class BiochemicalFiLM(nn.Module):
    """Zero-initialized Feature-wise Linear Modulation (FiLM) on residue features."""

    def __init__(self, cond_dim: int, hidden_dim: int):
        super().__init__()
        self.film_gen = nn.Linear(cond_dim, hidden_dim * 2)
        # Zero-init guarantees identity modulation h_tilde = h at epoch 0
        nn.init.zeros_(self.film_gen.weight)
        nn.init.zeros_(self.film_gen.bias)

    def forward(self, residue_feats: torch.Tensor, cond: torch.Tensor, mask: torch.Tensor):
        gamma_beta = self.film_gen(cond)  # [B, 2H]
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        modulated = (1.0 + gamma.unsqueeze(1)) * residue_feats + beta.unsqueeze(1)
        return clear_padding(modulated, mask), gamma, beta


class ToxicPrototypeMILPool(nn.Module):
    """Weakly-supervised Gated MIL Attention + Learnable Toxic Prototype Smooth Top-k Pooling.

    Naturally mask-safe softmax: prevents long-protein background residues from diluting
    sparse toxic pharmacophore loops, while producing residue-level toxicity attribution maps.
    """

    def __init__(self, hidden_dim: int, num_prototypes: int = 12,
                 attn_dim: int = 32, proto_temperature: float = 0.15):
        super().__init__()
        if num_prototypes < 1 or num_prototypes > hidden_dim or proto_temperature <= 0:
            raise ValueError("Invalid prototype count/temperature")
        self.num_prototypes = num_prototypes
        self.proto_temperature = proto_temperature

        # Learnable toxic pharmacophore prototypes
        self.prototypes = nn.Parameter(torch.empty(num_prototypes, hidden_dim))
        nn.init.orthogonal_(self.prototypes)

        # Gated MIL attention (Ilse et al., ICML 2018)
        self.attn_v = nn.Linear(hidden_dim, attn_dim)
        self.attn_u = nn.Linear(hidden_dim, attn_dim)
        self.attn_w = nn.Linear(attn_dim, 1)

        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim + num_prototypes, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

    def forward(self, values: torch.Tensor, mask: torch.Tensor):
        # 1. Prototype similarity & mask-safe softmax smooth Top-k pooling
        values = clear_padding(values, mask)
        h_norm = F.normalize(values, p=2, dim=-1, eps=1e-6)           # [B, L, H]
        p_norm = F.normalize(self.prototypes, p=2, dim=-1, eps=1e-6)  # [K, H]
        sim = torch.einsum("blh,kh->blk", h_norm, p_norm)             # [B, L, K]

        sim_masked = sim.masked_fill(~mask.unsqueeze(-1), -1e9)
        proto_attn = torch.softmax(sim_masked / self.proto_temperature, dim=1)  # [B, L, K]
        proto_scores = (proto_attn * sim).sum(dim=1)                  # [B, K], bounded in [-1, 1]

        # 2. Gated MIL attention pooling
        gate_h = torch.tanh(self.attn_v(values)) * torch.sigmoid(self.attn_u(values))
        attn_logits = self.attn_w(gate_h).squeeze(-1).masked_fill(~mask, -1e9)
        mil_weights = torch.softmax(attn_logits, dim=1)               # [B, L]
        mil_feat = torch.bmm(mil_weights.unsqueeze(1), values).squeeze(1)  # [B, H]

        pooled = self.out_proj(torch.cat([mil_feat, proto_scores], dim=-1))

        # 3. Residue-level toxicity attribution map for biological interpretability
        residue_max_proto_sim = sim.max(dim=-1).values.masked_fill(~mask, 0.0)
        aux = {
            "mil_attention": mil_weights,                 # [B, L]
            "proto_scores": proto_scores,                 # [B, K]
            "residue_proto_sim": residue_max_proto_sim,   # [B, L]
        }
        return pooled, aux

    def diversity_loss(self) -> torch.Tensor:
        """Orthogonality regularization to prevent prototype collapse."""
        p_norm = F.normalize(self.prototypes, p=2, dim=-1, eps=1e-6)
        gram = p_norm @ p_norm.t()
        eye = torch.eye(self.num_prototypes, device=gram.device, dtype=gram.dtype)
        return ((gram - eye) ** 2).mean()


class ProtoMILNeuroNet(nn.Module):
    """V8 Architecture: Multi-Layer ESM2 + FiLM-Conditioned Toxic Prototype MIL Network."""

    def __init__(
        self,
        input_dim: int = 640,
        num_esm_layers: int = 1,
        hidden_dim: int = 64,
        aa_embedding_dim: int = 16,
        attribute_dim: int = 8,
        dilations=(1, 2, 4),
        num_prototypes: int = 12,
        proto_temperature: float = 0.15,
        descriptor_dim: int = 432,
        anchor_hidden_dim: int = 128,
        dropout: float = 0.3,
        residual_dropout: float = 0.5,
        use_std_anchor: bool = True,
        use_film: bool = True,
        use_mil_proto: bool = True,
        use_desc_branch: bool = True,
    ):
        super().__init__()
        self.model_params = {
            k: v for k, v in locals().copy().items()
            if k not in {"self", "__class__"}
        }
        self.descriptor_dim = descriptor_dim
        self.use_std_anchor = use_std_anchor
        self.use_film = use_film
        self.use_mil_proto = use_mil_proto
        self.use_desc_branch = use_desc_branch

        # 1. Multi-layer ESM2 adaptive mixer (backward-compatible with single layer)
        self.layer_mixer = LayerWiseESM2Mixer(num_layers=num_esm_layers)

        # 2. Anti-dilution Global Semantic Anchor Path ([Mean, Std] or [Mean])
        anchor_in_dim = input_dim * 2 if use_std_anchor else input_dim
        self.anchor_encoder = nn.Sequential(
            SingletonSafeBatchNorm(anchor_in_dim),
            nn.Linear(anchor_in_dim, anchor_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(anchor_hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.anchor_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        # 3. Global Physicochemical / Descriptor Encoder
        if use_desc_branch or use_film:
            self.desc_encoder = nn.Sequential(
                SingletonSafeBatchNorm(descriptor_dim),
                nn.Linear(descriptor_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(residual_dropout),
            )

        # 4. Local Dilated Motif + FiLM + Toxic Prototype MIL Path
        if use_mil_proto:
            self.residue_proj = ResidueProjection(
                input_dim, hidden_dim, aa_embedding_dim, attribute_dim, dropout
            )
            self.motif_encoder = DilatedMotifEncoder(hidden_dim, dilations=dilations, dropout=dropout)
            if use_film:
                self.film = BiochemicalFiLM(cond_dim=hidden_dim, hidden_dim=hidden_dim)
            self.mil_pool = ToxicPrototypeMILPool(
                hidden_dim=hidden_dim,
                num_prototypes=num_prototypes,
                attn_dim=max(32, hidden_dim // 2),
                proto_temperature=proto_temperature,
            )

        # 5. Zero-Initialized Second-Order Cross-Modal Residual Head
        cross_dim = 0
        if use_mil_proto:
            cross_dim += hidden_dim * 2  # local_feat + (anchor_feat * local_feat)
        if use_desc_branch:
            cross_dim += hidden_dim * 2  # desc_feat + (anchor_feat * desc_feat)

        self.cross_head = None
        if cross_dim > 0:
            self.cross_head = nn.Sequential(
                nn.LayerNorm(cross_dim),
                nn.Dropout(residual_dropout),
                nn.Linear(cross_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(residual_dropout),
                nn.Linear(hidden_dim, 1),
            )
            # Zero-init guarantees exact anchor equivalence at training step 0
            nn.init.zeros_(self.cross_head[-1].weight)
            nn.init.zeros_(self.cross_head[-1].bias)

    def prototype_diversity_loss(self) -> torch.Tensor:
        if self.use_mil_proto:
            return self.mil_pool.diversity_loss()
        return torch.tensor(0.0, device=next(self.parameters()).device)

    def forward(self, batch: dict, return_aux: bool = False):
        mask = batch["mask"]
        if mask.dtype != torch.bool or mask.ndim != 2 or not mask.any(dim=1).all():
            raise ValueError("Every sequence needs at least one valid residue.")
        descriptors = batch["global_descriptors"]
        if descriptors.ndim != 2 or descriptors.shape[-1] != self.descriptor_dim:
            raise ValueError(f"Expected descriptors of shape [B, {self.descriptor_dim}], got {descriptors.shape}")

        # Step 1: Layer-wise ESM2 mixing
        embeddings = batch["residue_embeddings"]
        if embeddings.ndim == 4:
            embeddings = embeddings.masked_fill(~mask[:, None, :, None], 0.0)
        else:
            embeddings = clear_padding(embeddings, mask)
        global_res_emb, local_res_emb, layer_aux = self.layer_mixer(embeddings)

        # Step 2: Global semantic anchor
        if self.use_std_anchor:
            emb_mean, emb_std = masked_mean_std(global_res_emb, mask)
            anchor_in = torch.cat([emb_mean, emb_std], dim=-1)
        else:
            anchor_in = masked_mean(global_res_emb, mask)

        anchor_feat = self.anchor_encoder(anchor_in)         # [B, H]
        anchor_logit = self.anchor_head(anchor_feat).squeeze(-1)

        aux = {"anchor_logit": anchor_logit}
        if layer_aux is not None:
            aux.update(layer_aux)

        # Step 3: Descriptor encoding
        desc_feat = None
        if self.use_desc_branch or self.use_film:
            desc_feat = self.desc_encoder(descriptors)       # [B, H]

        # Step 4: Local FiLM + Prototype MIL branch
        cross_parts = []
        if self.use_mil_proto:
            local_h = self.residue_proj(
                local_res_emb, batch["aa_ids"], batch["residue_attributes"], mask
            )
            local_h = self.motif_encoder(local_h, mask)
            if self.use_film and desc_feat is not None:
                local_h, gamma, beta = self.film(local_h, desc_feat, mask)
                aux["film_gamma_norm"] = gamma.norm(dim=-1)
            local_feat, mil_aux = self.mil_pool(local_h, mask)
            aux.update(mil_aux)
            # First-order local feature + Second-order multiplicative cross-interaction
            cross_parts.extend([local_feat, anchor_feat * local_feat])

        if self.use_desc_branch and desc_feat is not None:
            # First-order descriptor feature + Second-order multiplicative cross-interaction
            cross_parts.extend([desc_feat, anchor_feat * desc_feat])

        # Step 5: Zero-init residual fusion
        logits = anchor_logit
        if self.cross_head is not None and cross_parts:
            cross_delta = self.cross_head(torch.cat(cross_parts, dim=-1)).squeeze(-1)
            logits = logits + cross_delta
            aux["cross_delta"] = cross_delta

        if return_aux:
            return logits, aux
        return logits

    def get_config(self):
        return {"architecture": "ProtoMILNeuroNet", **self.model_params}


class V8TrainingCriterion(nn.Module):
    """Label-smoothed BCE + Prototype orthogonality regularization."""

    def __init__(self, label_smoothing: float = 0.05, proto_div_weight: float = 0.05):
        super().__init__()
        self.label_smoothing = label_smoothing
        self.proto_div_weight = proto_div_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, model: ProtoMILNeuroNet):
        targets_f = targets.to(logits.dtype)
        if not 0.0 <= self.label_smoothing < 1.0 or self.proto_div_weight < 0:
            raise ValueError("Invalid V8 criterion configuration")
        if self.label_smoothing > 0.0:
            targets_smooth = targets_f * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
        else:
            targets_smooth = targets_f
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets_smooth)
        div_loss = model.prototype_diversity_loss()
        return bce_loss + self.proto_div_weight * div_loss, {
            "bce_loss": bce_loss.item(),
            "proto_div_loss": div_loss.item(),
        }
