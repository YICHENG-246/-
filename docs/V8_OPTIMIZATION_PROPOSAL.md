# NeuroHiera V8 模型创新优化方案书与核心代码实现

**项目名称：** `NeuroHiera`（蛋白质与多肽神经毒性预测）  
**文档版本：** V8 Proposal (`ProtoMILNeuroNet`)  
**整理日期：** 2026-11-19  
**核心目标：** 在不退化为原论文 `BiToxNet`（静态序列向量 + 10 类手工描述符 + RFE + 向量级 BAN）高仿版的前提下，直击 V7 在长蛋白（Protein）和跨模态交互上的核心瓶颈，以**强生物学归纳偏置 + 极低参数增量**实现性能突破与残基级可解释性。

---

## 1. V7 复盘与当前核心问题诊断

### 1.1 V6 $\to$ V7 实测对比：不对称增益揭示真正病灶

在同一原独立测试集（Protein 310 / Peptide 351 / Combined 661，15 个五折检查点集成，阈值由训练 OOF 确定为 $0.560 / 0.560 / 0.555$）上，V7 相对 V6 与原论文 `BiToxNet` 的对比如下（除 MCC 外单位均为 $\%$）：

| 数据集 | 模型 | Accuracy | Sensitivity | Specificity | MCC | AUC | V7 相对 V6 AUC 增益 | V7 与原文 AUC 差距 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Protein** ($L \ge 51$) | 原文 BiToxNet | 92.30 | 89.70 | 94.80 | 0.8460 | 98.20 | — | — |
| **Protein** ($L \ge 51$) | V6 原版 | 88.39 | 89.03 | 87.74 | 0.7678 | 94.11 | — | -4.09 |
| **Protein** ($L \ge 51$) | **V7 实测** | **87.74** | **83.23** | **92.26** | **0.7579** | **94.39** | **+0.28** | **-3.81** |
| **Peptide** ($L \le 50$) | 原文 BiToxNet | 96.00 | 94.90 | 97.10 | 0.9210 | 99.40 | — | — |
| **Peptide** ($L \le 50$) | V6 原版 | 87.46 | 85.80 | 89.14 | 0.7497 | 95.33 | — | -4.07 |
| **Peptide** ($L \le 50$) | **V7 实测** | **91.17** | **89.77** | **92.57** | **0.8237** | **97.06** | **+1.73** | **-2.34** |
| **Combined** | 原文 BiToxNet | 92.70 | 94.60 | 90.90 | 0.8550 | 97.50 | — | — |
| **Combined** | V6 原版 | 86.08 | 93.35 | 78.79 | 0.7293 | 94.55 | — | -2.95 |
| **Combined** | **V7 实测** | **88.20** | **84.59** | **91.82** | **0.7660** | **95.31** | **+0.76** | **-2.19** |

**核心诊断结论：** V7 通过模型瘦身、移除短肽退化的 128 分段/Transformer 并找回 `AAC+DPC` 描述符，成功治愈了 V6 的严重过拟合，在 Peptide 上一口气将 AUC 拉升了 $+1.73$ 个百分点（MCC $+0.074$）。但 **Protein 几乎原地踏步（仅 $+0.28$ 个百分点，Accuracy 反降 $-0.65$）**，说明当前瓶颈已从 V6 的“过拟合内耗”转移为以下四大深层缺陷：

### 1.2 V7 尚未解决的四大核心问题

1. **长蛋白的“稀疏毒力域”被全局均值严重稀释（Protein 落后的首要原因）**
   * **生物学事实：** 神经毒性具有显著的**稀疏决定性（Sparse Causality）**。短肽几乎全长皆为药效团，因此均值池化和相邻二肽（`DPC`）非常有效；但长蛋白（如 $200 \sim 500\text{ aa}$ 的三指毒素或磷脂酶神经毒素）往往只有 $15 \sim 30\text{ aa}$ 的局部功能环或催化口袋决定神经毒性，其余 $85\%$ 以上只是非毒力骨架。
   * **V7 缺陷：** 主干仅使用 `masked_mean` 做全序列平均，直接稀释了局部强激活信号；而局部分支仅有 1 层卷积加高强度约束（`residual_dropout = 0.5` + 零初始化），在长序列中难以精准捞出分散在远端的多个毒力活性位点。
2. **跨模态融合退化为“一阶线性相加”，丢失乘性条件交互**
   * V7 采用 `logits = b0_logit + desc_delta + local_delta`，在数学上是严格可加的（Additive）。它只能学到“ESM2 像毒素 $+$ 理化组成像毒素”，而学不到“**当且仅当**序列呈现特定通道结合骨架（ESM2 信号），**且**具备特定半胱氨酸结/强阳离子微环境（生化与局部信号）时，才表现为神经毒性”这种**二阶乘性交互（Multiplicative Interaction）**。
3. **仅榨取 ESM2-150M 最后一层，表征来源过于单一**
   * 目前冻结特征仅提取 ESM2-150M 的第 30 层（顶层）。顶层表征高度偏向全局进化同源性，而**中高层（如第 12、18、24、28 层）包含更丰富的局部二级结构、残基接触与理化微环境信息**。只用单一顶层导致模型在脱离 10 类复杂手工描述符时，缺乏足够的结构细节支撑。
4. **正类概率分布聚集度不足，高阈值下敏感度大幅滑坡**
   * V7 在 OOF 上选定的阈值为 $0.560 / 0.560 / 0.555$，虽然守住了特异度（$91.8\% \sim 92.6\%$），但导致 Protein 和 Combined 的敏感度分别跌至 $83.23\%$ 和 $84.59\%$（较原文低 $6.47$ 和 $10.01$ 个百分点）。这说明难分正样本（特别是低同源性长蛋白神经毒素）的 Logit 得分偏低，缺乏对局部毒力基序的锐利响应。

---

## 2. V8 创新架构设计：`ProtoMILNeuroNet`

### 2.1 范式跃迁：为什么 V8 不是 BiToxNet 的高仿版？

与其照搬 BiToxNet 的“压扁全序列 + 10 类手工特征 + 离线 RFE + 向量级 BAN”，V8 直接针对 BiToxNet 丢失空间定位与过度依赖手工工程的盲区，建立全新的**多层级弱监督多实例毒力原型范式**：

| 对比维度 | 原论文 `BiToxNet` | V7 过渡版 (`LeanResidualNeuroNet`) | **V8 创新范式 (`ProtoMILNeuroNet`)** |
| :--- | :--- | :--- | :--- |
| **问题建模范式** | 全局序列静态二分类 | 均值锚点 + 独立残差加和 | **弱监督多实例学习（MIL）+ 可学习毒力药效团原型** |
| **ESM2 特征挖掘** | 仅取最后 1 层，直接全序列压缩 | 仅取最后 1 层（`masked_mean`） | **跨层双路由自适应融合（中层局部结构 + 顶层进化语义）** |
| **跨模态融合机制** | 末端向量级双线性交互（BAN） | Logit 级一阶线性相加 | **前段残基级 FiLM 物理调制 + 末端低参乘性门控交互** |
| **长蛋白适应性** | 全序列平均，毒力环信号易稀释 | 均值主干稀释，局部分支感受野偏短 | **空洞多尺度局部编码 + 长度不变平滑 Top-$k$ 原型池化 + `[Mean, Std]` 锚点** |
| **可解释性** | 黑盒（仅输出全局概率） | 有限单头注意力权重 | **白盒级残基毒性归因图谱（定位毒力环与匹配的药效团原型）** |

### 2.2 四大核心创新模块详解

#### 创新 1：ESM2 跨层双路由自适应混合（`LayerWiseESM2Mixer`）
* **设计动机：** 用极少标量参数释放预训练模型内部的多层级结构知识，替代对繁琐外部手工特征的过度依赖。
* **数学机制：** 提取冻结 ESM2-150M 的 $M$ 个代表性隐层（推荐最后 6 层，或等距抽样第 $[6, 12, 18, 24, 27, 30]$ 层），张量形状为 $[B, M, L, 640]$。引入两组独立的可学习 Softmax 标量权重 $w^{(g)}, w^{(l)} \in \Delta^{M-1}$（仅增加 $2M = 12$ 个参数，零过拟合风险）：
  $$E_{\text{global}} = \sum_{m=1}^{M} w^{(g)}_m E^{(m)}, \qquad E_{\text{local}} = \sum_{m=1}^{M} w^{(l)}_m E^{(m)}$$
  * $E_{\text{global}}$ 自动偏向顶层，服务于全局进化语义锚点；
  * $E_{\text{local}}$ 自动吸收中高层局部结构特征，服务于残基级毒力位点发现。
* **向后兼容：** 当输入仍为现有单层缓存 $[B, L, 640]$ 时，模块自动旁路直通，支持渐进式升级。

#### 创新 2：残基级物理条件调制（`BiochemicalFiLM`）
* **设计动机：** 不在最后做厚重的双线性矩阵外积，而是在局部序列扫描之前，让宏观生化先验直接“调焦”微观残基表征。
* **数学机制：** 将全局生化描述符 $d$ 经轻量瓶颈编码为 $h_d \in \mathbb{R}^{64}$，生成缩放与偏移调制向量 $(\gamma, \beta) = \text{Linear}(h_d)$（最后一层**严格零初始化**），对空洞卷积后的每个有效残基特征 $h_i$ 执行特征级线性调制（FiLM）：
  $$\tilde{h}_i = (1 + \gamma) \odot h_i + \beta$$
* **生物学意义：** 当全局先验指示该序列具有高 Cys 密度、高阳离子电荷或特定二肽偏倚时，FiLM 会放大逐残基通道中与二硫键结（ICK）或离子通道阻断相关的响应，让后续 MIL 池化在几百个残基中一眼锁定毒力环。

#### 创新 3：弱监督多实例毒力原型池化（`ToxicPrototypeMILPool`）
* **设计动机：** 彻底攻克 Protein（$L \ge 51$）的信号稀释痛点，同时在 Peptide（$L \le 50$）上保持高灵敏度。
* **局部空洞编码（`DilatedMotifEncoder`）：** 用并行深度可分离空洞卷积 `kernel_size = 3, dilations = (1, 2, 4)` 替代普通大核卷积。有效感受野覆盖 $3, 5, 9$ 个残基（涵盖 $\beta$-turn 到小型发夹环），同时大幅减少短肽边缘的零填充伪影与参数量。
* **可学习毒力原型与长度不变平滑 Top-$k$ 池化：** 设定 $K$ 个可学习单位范数毒力药效团原型 $P = \{p_1, \dots, p_K\} \subset \mathbb{R}^{H}$（如 $K = 12$）。对每个有效残基 $\tilde{h}_i$ 计算余弦相似度 $s_{i,k} = \langle \hat{h}_i, \hat{p}_k \rangle$。采用温度缩放的注意力加权平滑最大值（Soft Top-$k$ Pooling）：
  $$a_{i,k} = \frac{\exp(s_{i,k} / \tau)}{\sum_{j \in \mathcal{V}} \exp(s_{j,k} / \tau)}, \qquad r_k = \sum_{i \in \mathcal{V}} a_{i,k} s_{i,k} \in [-1, 1]$$
  * **抗长度稀释特性：** 无论序列长 $20\text{ aa}$ 还是 $600\text{ aa}$，只要序列中存在极少数与第 $k$ 个毒力原型高度匹配的残基，在低温 $\tau \approx 0.15$ 下，$r_k$ 就会敏锐激活至接近 $+1$，完全不受其余 $90\%$ 非毒力背景残基的稀释！
* **门控多实例注意力（Gated MIL Attention）：** 同步计算残基级门控重要性权重：
  $$\alpha_i = \text{Softmax}_i\Big(w_a^\top \big(\tanh(V \tilde{h}_i) \odot \sigma(U \tilde{h}_i)\big)\Big), \qquad h_{\text{mil}} = \sum_{i \in \mathcal{V}} \alpha_i \tilde{h}_i$$
  输出向量 $[h_{\text{mil}} \Vert r]$，并将 $\alpha_i$ 与 $\max_k s_{i,k}$ 保留为**白盒级残基毒性归因图谱**。

#### 创新 4：抗稀释 `[Mean, Std]` 锚点 + 零初始化乘性交互头
* **锚点升级：** 长蛋白均值会抹平局部极端激活，而跨残基**标准差（`masked_std`）**能保留序列内部的局部异质性。将主干锚点输入从 `Mean(640)` 升级为 `[Mean(640), Std(640)]`（经 `BatchNorm1d` 保留跨样本通道尺度），得到语义锚点特征 $u_{\text{anchor}} \in \mathbb{R}^{64}$ 与基准 Logit $z_{\text{anchor}}$。
* **低参乘性交互修正（恢复二阶跨模态交互，同时锁死防过拟合底线）：**
  $$u_{\text{cross}} = \big[\, u_{\text{local}} \,\Vert\, u_{\text{desc}} \,\Vert\, (u_{\text{anchor}} \odot u_{\text{local}}) \,\Vert\, (u_{\text{anchor}} \odot u_{\text{desc}}) \,\big]$$
  $$z_{\text{final}} = z_{\text{anchor}} + \text{MLP}_{\text{zero-init}}(u_{\text{cross}})$$
  * `u_anchor * u_local` 与 `u_anchor * u_desc` 以**零额外双线性权重张量**的代价实现了真正的二阶跨模态乘性交互；
  * 末端线性层严格零初始化，确保训练起点 $100\%$ 锚定强基线，整个下游模型总可训练参数控制在 **约 $30$ 万以内**（仅为 V6 的四分之一）。

### 2.3 损失函数与训练校准机制

为了修复原型坍缩（所有原型学成同一个向量）以及 V7 正类敏感度偏低的问题，V8 引入组合训练目标：

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{Smoothed-BCE}}(z_{\text{final}}, y; \epsilon=0.05) + \lambda_{\text{div}} \mathcal{L}_{\text{div}}(P)$$

其中原型正交多样性正则项为（推荐 $\lambda_{\text{div}} = 0.05$）：
$$\mathcal{L}_{\text{div}}(P) = \frac{1}{K^2} \left\Vert \hat{P}\hat{P}^\top - I_K \right\Vert_F^2$$

配合 **折内温度缩放校准（Temperature Scaling）** + **五折概率集成** + **平衡敏感度与特异度的 MCC/Youden 最优阈值寻优**（替代过度保守的单一高阈值）。

---

## 3. V8 关键代码实现（PyTorch）

以下代码可直接保存为 `src/v8_protomil_model.py`，严格保持与原 `NeuroHiera` 训练管线兼容的 `forward(batch, return_aux=False)` 和 `get_config()` 接口。支持单层/多层 ESM2 缓存自动适配，并内置全部消融实验开关。

```python
"""V8: Multi-Layer ESM2 + Biochemical FiLM + Weakly-Supervised Toxic Prototype MIL Network."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.layers import ResidueProjection, clear_padding, masked_mean


def masked_mean_std(values: torch.Tensor, mask: torch.Tensor, eps: float = 1e-5):
    """Compute length-safe masked mean and masked std over residue dimension L."""
    mean = masked_mean(values, mask)
    mask_f = mask.unsqueeze(-1).to(values.dtype)
    diff_sq = ((values - mean.unsqueeze(1)) ** 2) * mask_f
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

    Naturally length-invariant: prevents long-protein background residues from diluting
    sparse toxic pharmacophore loops, while producing residue-level toxicity attribution maps.
    """

    def __init__(self, hidden_dim: int, num_prototypes: int = 12,
                 attn_dim: int = 32, proto_temperature: float = 0.15):
        super().__init__()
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
        # 1. Prototype similarity & length-invariant smooth Top-k pooling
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
            nn.BatchNorm1d(anchor_in_dim),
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
                nn.BatchNorm1d(descriptor_dim),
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
        if not mask.any(dim=1).all():
            raise ValueError("Every sequence needs at least one valid residue.")
        descriptors = batch["global_descriptors"]
        if descriptors.ndim != 2 or descriptors.shape[-1] != self.descriptor_dim:
            raise ValueError(f"Expected descriptors of shape [B, {self.descriptor_dim}], got {descriptors.shape}")

        # Step 1: Layer-wise ESM2 mixing
        global_res_emb, local_res_emb, layer_aux = self.layer_mixer(batch["residue_embeddings"])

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
```

### 3.1 配套工具代码：多层 ESM2 缓存提取与折内温度校准

在升级至多层 ESM2 缓存时，仅需在现有的缓存提取脚本中开启 `output_hidden_states=True`，抽取指定的 6 个层级（推荐 `[6, 12, 18, 24, 27, 30]`）并以 `float16` 存储（加载到训练批时转 `float32`），即可将磁盘占用控制在合理范围：

```python
"""Helper snippet for extracting 6-layer ESM2-150M residue states and fold temperature scaling."""

import torch
import torch.nn.functional as F

SELECTED_ESM2_LAYERS = (6, 12, 18, 24, 27, 30)  # For esm2_t30_150M_UR50D (30 transformer blocks)


@torch.no_grad()
def extract_multilayer_esm2_window(esm_model, input_ids, attention_mask, layers=SELECTED_ESM2_LAYERS):
    """Returns [B, len(layers), L_valid, 640] in float16 after stripping <cls> and <eos>."""
    outputs = esm_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
    )
    hidden_states = outputs.hidden_states  # tuple of 31 tensors: [emb, layer1, ..., layer30]
    stacked = torch.stack([hidden_states[idx] for idx in layers], dim=1)  # [B, M, L_pad, 640]
    return stacked.to(torch.float16)


def fit_temperature_scaling(val_logits: torch.Tensor, val_labels: torch.Tensor, max_iter: int = 100) -> float:
    """Fit scalar temperature T > 0 on fold validation logits to align cross-fold probability scales."""
    log_temp = torch.zeros(1, requires_grad=True, device=val_logits.device)
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=max_iter)
    labels_f = val_labels.to(val_logits.dtype)

    def closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=10.0)
        loss = F.binary_cross_entropy_with_logits(val_logits / temp, labels_f)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_temp).clamp(min=0.05, max=10.0).item())
```

---

## 4. 严格防泄露的实验验证与创新证明路线图

> **合规红线：** 由于原独立测试集在 V6 与 V7 阶段均已被评估查看，**V8 的所有模块选择、超参数调优、温度校准与阈值寻优必须 $100\%$ 严格限制在训练集五折交叉验证（5-Fold CV）内部完成**。五折评价统一报告 `5-Fold Mean ± SD` 的 AUC / MCC / Sensitivity / Specificity，并搭配折内温度校准后的 `pooled OOF`。若用于最终论文投稿宣称绝对盲测泛化性，须额外准备未参与任何开发的独立外部测试集（如最新收录的 UniProt / ToxProt 神经毒素序列）。

### Phase 0：摸底审计（先确认差距的真实底牌，耗时半天）

1. **V7 分支幅值解剖：** 打印现有 V7 五折模型输出的 $\text{std}(\text{desc\_delta}) / \text{std}(\text{b0\_logit})$ 与 $\text{std}(\text{local\_delta}) / \text{std}(\text{b0\_logit})$，确认 V7 在 Protein 上停滞是否因 `local_delta` 被零初始化+高 Dropout 压制导致几乎未发力。
2. **BiToxNet 公开仓库核查：** 检查作者 GitHub 仓库 `Code/model.py` 与特征生成脚本，核实：
   * BAN 是否确实为序列级固定向量输入；
   * 原文 10 类描述符的 RFE 特征选择是否在训练/测试划分之前执行（排查基准是否存在特征泄露）。

### Phase 1：单层缓存下的 V8 架构增量验证（零重提特征，耗时半天）

直接复用现有单层 ESM2-150M 缓存（`num_esm_layers = 1`）与现有 432 维描述符，在同一 5 折划分与随机种子（`seed = 42 + fold`）下跑 4 组阶梯消融：

| 实验编号 | 配置开关 | 验证目标 |
| :--- | :--- | :--- |
| **V8-A0** | `use_std_anchor=True, use_mil_proto=False, use_desc_branch=True` | 检验引入 `[Mean, Std]` 锚点 + 二阶乘性交互（`anchor * desc`）相对 V7 的增益，重点观察 **Protein AUC** 是否突破瓶颈。 |
| **V8-A1** | 开启 `use_mil_proto=True, use_film=False` | 检验弱监督毒力原型池化（`ToxicPrototypeMILPool`）与空洞卷积在长蛋白抗稀释上的独立净增益。 |
| **V8-A2** | 开启 `use_mil_proto=True, use_film=True` | 检验残基级 `BiochemicalFiLM` 物理调制对毒力位点定位和难分正样本敏感度的提升。 |

### Phase 2：激活多层级 ESM2 融合（突破单层表征上限，耗时 1 天）

* 运行 3.1 节脚本提取并缓存 ESM2-150M 的 6 个隐层（`[6, 12, 18, 24, 27, 30]`），将 `num_esm_layers` 设为 `6`，运行 **V8-Full**。
* **核心检验指标：**
  1. 观察 `aux["global_layer_weights"]` 与 `aux["local_layer_weights"]` 在训练后的分化情况（预期局部路由显著偏向中高层，全局路由偏向顶层——这是极佳的论文消融图）；
  2. 对比单层 V8-A2 与多层 V8-Full 在三个数据集 5 折 CV 上的 AUC 与 Sensitivity 跃升幅度。

### Phase 3：特征起跑线拉平对比（可选对照，用于论文公平评测）

* 若 Phase 2 完成后仍希望与原论文 10 类描述符做绝对公平的架构对决，可将 `descriptor_dim` 扩展至包含 `PAAC / CKSAAGP / DistancePair / BLOSUM62`（严格在**每个训练折内部**执行特征标准化与 RFE/方差初筛），在同一输入特征下对比 **V8 (`ProtoMILNeuroNet`) vs 复现版 `BiToxNet (BAN)`**，直接验证 V8 架构本身的代差优势。

### Phase 4：生物学可解释性验证（拉开论文审稿差距的杀手锏）

这是静态向量版 `BiToxNet` 无法做到的核心亮点：
* 从验证集提取若干已知晶体结构或功能域标注的典型神经毒素（如 $\alpha$-银环蛇毒素、芋螺毒素 Conotoxins、蝎神经毒素）；
* 导出 V8 输出的逐残基注意力权重 `aux["mil_attention"]` 与原型相似度曲线 `aux["residue_proto_sim"]`；
* 将高分残基映射至序列的 **二硫键半胱氨酸位点（Cys）、$\beta$-发夹结合环或离子通道阻断活性位点**，定量计算模型高亮残基与真实功能位点的富集度（Enrichment / Precision@Top-$k$），从生物学机理层面坐实 V8 的创新价值。

---

## 5. V8 推荐训练超参数与健康验收标准

### 5.1 推荐训练配置

| 参数项 | 推荐值 | 说明 |
| :--- | :--- | :--- |
| 优化器 | `AdamW` | 差分权重衰减：锚点与主干 `wd = 1e-3`，`cross_head` 与 `desc_encoder` `wd = 1e-2` |
| 学习率与调度 | 初始 `lr = 5e-4`，`CosineAnnealingLR` + 3 轮 Warmup | 防止初期过快收敛到尖锐极小值，稳定五折最佳轮次 |
| 损失函数 | `V8TrainingCriterion(label_smoothing=0.05, proto_div_weight=0.05)` | 抑制 Logit 膨胀与原型坍缩，改善敏感度与校准度 |
| 梯度裁剪 | `max_norm = 1.0` | 稳定空洞卷积与原型温度缩放梯度 |
| 阈值寻优 | 校准后五折 OOF 上最大化 `MCC`（约束 $|\text{Sen} - \text{Spe}| \le 5\%$） | 避免如 V7 般阈值偏高导致敏感度跌至 $83\% \sim 84\%$ |

### 5.2 健康度验收指标

1. **Train / Val BCE 差距健康：** 最佳检查点控制在约 $0.18 \sim 0.25$ / $0.24 \sim 0.32$ 区间，无背题式发散。
2. **原型多样性达标：** `proto_div_loss` 收敛至 $< 0.05$，且测试集样本能激活多个不同的毒力原型（而非单一原型主导）。
3. **长蛋白瓶颈突破：** Protein 五折 `Mean AUC` 显著超越 V7 基线，且长度分桶分析中 $L > 150$ 的长序列错误率明显下降。
4. **敏感度与特异度双优：** 在保持 Specificity $\ge 90\%$ 的前提下，Protein 与 Combined 的 Sensitivity 恢复至 $88\% \sim 92\%$ 区间。
