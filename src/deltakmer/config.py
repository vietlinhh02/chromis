"""Configuration dataclasses and analytical parameter-budget auditing for DeltaKmer."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

VALID_VARIANTS = ("transformer", "bi_ssm", "pure_deltanet", "hybrid_no_ple", "deltakmer")
VALID_PLE_INJECTION_MODES = ("per_layer", "input_only")


def estimate_layer_mixer_params(
    mixer_type: str,
    d_model: int,
    n_heads: int,
    ssm_d_state: int = 64,
    ssm_expand: int = 2,
    use_fla_deltanet: bool = False,
) -> int:
    """Exact parameter count of a single sequence mixer block in `src/deltakmer/blocks.py`."""
    if mixer_type in ("dense_attn", "sparse_attn"):
        # _SingleStrandAttention (qkv: 3d^2, out_proj: d^2) + out_mix RCLinear (2d^2)
        return 6 * d_model * d_model

    if mixer_type == "deltanet":
        # ReferenceGatedDeltaNet: qkv(3d^2) + alpha/beta(2(dH+H)) + gate(d^2) + out(d^2) + conv(5d)
        # FLAGatedDeltaNet (expand_v=1, head_dim=d/H): identical matmuls + 3 depthwise convs + o_norm (+8d/dir)
        conv_norm_terms = 13 * d_model if use_fla_deltanet else 5 * d_model
        single = 5 * d_model * d_model + 2 * d_model * n_heads + 2 * n_heads + conv_norm_terms
        return 2 * single + 2 * d_model * d_model

    if mixer_type == "bi_ssm":
        # ReferenceMamba2 / Mamba2SSM per direction + out_mix RCLinear (2d^2)
        d_inner = d_model * ssm_expand
        conv_dim = d_inner + 2 * ssm_d_state
        in_proj = d_model * (d_inner + conv_dim + n_heads)
        short_conv = 5 * conv_dim  # kernel_size=4 + bias
        ssm_scalars = 3 * n_heads  # dt_bias, A_log, D
        norm = d_inner
        out_proj = d_inner * d_model
        single = in_proj + short_conv + ssm_scalars + norm + out_proj
        return 2 * single + 2 * d_model * d_model

    raise ValueError(f"Unknown mixer_type: {mixer_type}")


@dataclass
class DeltaKmerConfig:
    variant: str = "deltakmer"  # transformer | bi_ssm | pure_deltanet | hybrid_no_ple | deltakmer
    vocab_size: int = 8
    d_model: int = 128          # per-strand hidden dim (total paired hidden = 2 * d_model)
    n_layers: int = 8
    n_heads: int = 4
    sparse_interval: int = 4    # 1-indexed: layers 4, 8, 12... use Block-Sparse Attention
    sparse_block_size: int = 64
    sparse_top_k_blocks: int = 4
    ssm_d_state: int = 64       # state dim N for B2 bi_ssm (Mamba-2 / SSD)
    ssm_expand: int = 2         # inner expansion factor for B2 bi_ssm
    ssm_chunk_size: int = 64    # chunk size for pure-PyTorch chunked SSD fallback
    use_rc_equivariance: bool = True
    use_rc_ple: bool = True
    ple_injection_mode: str = "per_layer"  # per_layer | input_only
    ple_k_values: list[int] = field(default_factory=lambda: [3, 6])
    ple_dim: int = 64
    mlp_ratio: float = 2.667
    iso_active_params: bool = True  # match baseline FFN width to 3:1 hybrid active param budget
    dropout: float = 0.0
    max_seq_len: int = 4096
    rms_norm_eps: float = 1e-6
    gradient_checkpointing: bool = False

    def __post_init__(self) -> None:
        if self.variant not in VALID_VARIANTS:
            raise ValueError(f"Unknown variant '{self.variant}'. Expected one of {VALID_VARIANTS}")
        if self.ple_injection_mode not in VALID_PLE_INJECTION_MODES:
            raise ValueError(
                f"Unknown ple_injection_mode '{self.ple_injection_mode}'. "
                f"Expected one of {VALID_PLE_INJECTION_MODES}"
            )
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.variant in ("transformer", "bi_ssm", "pure_deltanet", "hybrid_no_ple"):
            self.use_rc_ple = False

    def layer_type(self, layer_idx: int) -> str:
        """Return mixer type for 0-indexed layer."""
        if self.variant == "transformer":
            return "dense_attn"
        if self.variant == "bi_ssm":
            return "bi_ssm"
        if self.variant == "pure_deltanet":
            return "deltanet"
        # hybrid_no_ple and deltakmer follow Qwen-4 style (sparse_interval-1)x DeltaNet + 1x SparseAttn
        if self.sparse_interval > 0 and ((layer_idx + 1) % self.sparse_interval == 0):
            return "sparse_attn"
        return "deltanet"

    def layer_uses_rc_ple(self, layer_idx: int) -> bool:
        """Return whether 0-indexed layer injects RC-PLE."""
        if not self.use_rc_ple:
            return False
        if self.ple_injection_mode == "per_layer":
            return True
        # input_only injects once at the backbone input boundary (layer 0 entry)
        return layer_idx == 0

    def mlp_hidden_dim(self) -> int:
        """Return per-strand SwiGLU hidden width, iso-matched to the 3:1 hybrid active budget when enabled."""
        nominal = int(math.ceil((self.d_model * self.mlp_ratio) / 64) * 64)
        if not self.iso_active_params or self.variant in ("deltakmer", "hybrid_no_ple"):
            return nominal

        # Reference 3:1 hybrid average mixer params per layer
        n_sparse = sum(
            1
            for i in range(self.n_layers)
            if self.sparse_interval > 0 and ((i + 1) % self.sparse_interval == 0)
        )
        n_delta = self.n_layers - n_sparse
        ref_mixer_total = n_delta * estimate_layer_mixer_params(
            "deltanet", self.d_model, self.n_heads, self.ssm_d_state, self.ssm_expand
        ) + n_sparse * estimate_layer_mixer_params(
            "sparse_attn", self.d_model, self.n_heads, self.ssm_d_state, self.ssm_expand
        )
        self_mixer_total = sum(
            estimate_layer_mixer_params(
                self.layer_type(i), self.d_model, self.n_heads, self.ssm_d_state, self.ssm_expand
            )
            for i in range(self.n_layers)
        )
        # Each layer's RCSwiGLU has 6 * d_model * hidden_dim parameters;
        # align to 16 (2x TensorCore tile width) for tight <=1.5% iso-active matching.
        delta_hidden = (ref_mixer_total - self_mixer_total) / (6.0 * self.d_model * self.n_layers)
        aligned = int(round((nominal + delta_hidden) / 16.0)) * 16
        return max(32, aligned)

    def estimate_parameters(self, use_fla_deltanet: bool = False) -> dict[str, int]:
        """Exact pure-Python parameter count breakdown matching `DeltaKmerBackbone.count_parameters()`."""
        mlp_hidden = self.mlp_hidden_dim()
        token_emb = self.vocab_size * self.d_model
        final_norm = self.d_model

        mixer_total = sum(
            estimate_layer_mixer_params(
                self.layer_type(i),
                self.d_model,
                self.n_heads,
                self.ssm_d_state,
                self.ssm_expand,
                use_fla_deltanet=use_fla_deltanet,
            )
            for i in range(self.n_layers)
        )
        norms_total = self.n_layers * (2 * self.d_model)
        mlp_total = self.n_layers * (6 * self.d_model * mlp_hidden)
        active_backbone = token_emb + final_norm + mixer_total + norms_total + mlp_total

        n_ple_layers = sum(1 for i in range(self.n_layers) if self.layer_uses_rc_ple(i))
        per_ple = (
            sum(((4 ** k) + 1) * self.ple_dim for k in self.ple_k_values)
            + self.ple_dim * self.d_model
            + self.d_model
        )
        rc_ple = n_ple_layers * per_ple
        lm_head = self.vocab_size * self.d_model

        return {
            "total": active_backbone + rc_ple,
            "active_backbone": active_backbone,
            "rc_ple": rc_ple,
            "lm_head": lm_head,
            "mlp_hidden": mlp_hidden,
        }


def audit_ablation_param_budget(
    base_cfg: DeltaKmerConfig,
    variants: Sequence[str] = VALID_VARIANTS,
    max_spread_pct: float = 3.0,
    use_fla_deltanet: bool = False,
) -> dict[str, Any]:
    """Audit active backbone parameter parity across ablation variants."""
    per_variant: dict[str, dict[str, int]] = {}
    for variant in variants:
        cfg_v = copy.deepcopy(base_cfg)
        cfg_v.variant = variant
        cfg_v.use_rc_ple = variant == "deltakmer"
        cfg_v.__post_init__()
        per_variant[variant] = cfg_v.estimate_parameters(use_fla_deltanet=use_fla_deltanet)

    actives = [v["active_backbone"] for v in per_variant.values()]
    min_active = min(actives)
    max_active = max(actives)
    spread_pct = 100.0 * (max_active - min_active) / max(1, min_active)
    return {
        "variants": per_variant,
        "min_active_backbone": min_active,
        "max_active_backbone": max_active,
        "spread_pct": round(spread_pct, 4),
        "max_allowed_spread_pct": max_spread_pct,
        "within_budget": spread_pct <= max_spread_pct,
    }


@dataclass
class TrainConfig:
    seq_len: int = 1024
    batch_size: int = 8
    grad_accum_steps: int = 2
    max_steps: int = 200
    lr: float = 6.0e-4
    min_lr: float = 6.0e-5
    warmup_steps: int = 20
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    mask_prob: float = 0.15
    bf16: bool = True
    log_every: int = 10
    eval_every: int = 50
    save_every: int = 100


def load_yaml_config(path: str | Path) -> tuple[str, int, DeltaKmerConfig, TrainConfig]:
    import yaml

    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    exp_name = raw.get("experiment_name", "deltakmer_exp")
    seed = int(raw.get("seed", 42))
    model_cfg = DeltaKmerConfig(**raw.get("model", {}))
    train_cfg = TrainConfig(**raw.get("training", {}))
    return exp_name, seed, model_cfg, train_cfg
