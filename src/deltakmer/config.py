"""Configuration dataclasses for DeltaKmer models and training runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


VALID_VARIANTS = ("transformer", "bi_ssm", "pure_deltanet", "hybrid_no_ple", "deltakmer")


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
    ple_k_values: list[int] = field(default_factory=lambda: [3, 6])
    ple_dim: int = 64
    mlp_ratio: float = 2.667
    dropout: float = 0.0
    max_seq_len: int = 4096
    rms_norm_eps: float = 1e-6
    gradient_checkpointing: bool = False

    def __post_init__(self) -> None:
        if self.variant not in VALID_VARIANTS:
            raise ValueError(f"Unknown variant '{self.variant}'. Expected one of {VALID_VARIANTS}")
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
