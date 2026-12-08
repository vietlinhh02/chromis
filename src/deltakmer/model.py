"""DeltaKmer Backbone, Masked Language Model, and RC-Invariant Sequence Classifier."""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .blocks import DeltaKmerBlock, RCRMSNorm
from .config import DeltaKmerConfig
from .rc_ple import extract_kmer_ids_batch
from .tokenizer import COMPLEMENT_ID_MAP, PAD_ID


def build_complement_token_map(vocab_size: int) -> torch.Tensor:
    mapping = list(range(vocab_size))
    for k, v in COMPLEMENT_ID_MAP.items():
        if k < vocab_size and v < vocab_size:
            mapping[k] = v
    return torch.tensor(mapping, dtype=torch.long)


class DeltaKmerBackbone(nn.Module):
    """Exact RC-equivariant DeltaKmer backbone producing paired (h_fwd, h_rc) representations."""

    def __init__(
        self,
        cfg: DeltaKmerConfig,
        prefer_fla: bool = True,
        prefer_mamba_ssm: bool | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.gradient_checkpointing = bool(cfg.gradient_checkpointing)
        use_mamba_ssm = prefer_fla if prefer_mamba_ssm is None else prefer_mamba_ssm

        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=PAD_ID)
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.token_emb.weight[PAD_ID].zero_()

        self.register_buffer(
            "comp_map", build_complement_token_map(cfg.vocab_size), persistent=False
        )
        self.layers = nn.ModuleList(
            [
                DeltaKmerBlock(
                    cfg,
                    layer_idx=i,
                    prefer_fla=prefer_fla,
                    prefer_mamba_ssm=use_mamba_ssm,
                )
                for i in range(cfg.n_layers)
            ]
        )
        self.final_norm = RCRMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        """Enable or disable per-layer activation checkpointing for long-context training."""
        self.gradient_checkpointing = bool(enabled)

    @staticmethod
    def _make_layer_fn(
        layer: DeltaKmerBlock,
        kmer_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] | None,
    ) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
        def _fn(hf: torch.Tensor, hr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return layer(hf, hr, kmer_cache=kmer_cache)

        return _fn

    def forward(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Args:
            input_ids: LongTensor [B, L]
        Returns:
            (h_fwd, h_rc): each FloatTensor [B, L, d_model]
        """
        comp_ids = self.comp_map[input_ids]
        h_fwd = self.token_emb(input_ids)
        h_rc = self.token_emb(comp_ids)

        kmer_cache = None
        if self.cfg.use_rc_ple:
            kmer_cache = {
                k: extract_kmer_ids_batch(input_ids, k) for k in self.cfg.ple_k_values
            }

        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        for layer in self.layers:
            if use_ckpt:
                h_fwd, h_rc = grad_checkpoint(
                    self._make_layer_fn(layer, kmer_cache),
                    h_fwd,
                    h_rc,
                    use_reentrant=False,
                )
            else:
                h_fwd, h_rc = layer(h_fwd, h_rc, kmer_cache=kmer_cache)

        return self.final_norm(h_fwd, h_rc)

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        ple = sum(
            p.numel()
            for name, p in self.named_parameters()
            if "rc_ple" in name
        )
        return {"total": total, "active_backbone": total - ple, "rc_ple": ple}


class DeltaKmerForMaskedLM(nn.Module):
    """Exact RC-equivariant Masked Language Model head for DNA pretraining."""

    def __init__(
        self,
        cfg: DeltaKmerConfig,
        prefer_fla: bool = True,
        prefer_mamba_ssm: bool | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.backbone = DeltaKmerBackbone(
            cfg, prefer_fla=prefer_fla, prefer_mamba_ssm=prefer_mamba_ssm
        )
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.register_buffer(
            "comp_map", build_complement_token_map(cfg.vocab_size), persistent=False
        )

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.backbone.set_gradient_checkpointing(enabled)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        h_fwd, h_rc = self.backbone(input_ids)
        logits_fwd = self.lm_head(h_fwd)                       # [B, L, V]
        logits_rc_raw = self.lm_head(h_rc)                     # [B, L, V]
        # Re-index reverse-strand logits to forward-strand base labels (A<->T, C<->G)
        logits_rc_aligned = logits_rc_raw.index_select(dim=-1, index=self.comp_map)
        logits = 0.5 * (logits_fwd + logits_rc_aligned)

        out: dict[str, torch.Tensor] = {"logits": logits}
        if labels is not None:
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=-100,
            )
            out["loss"] = loss
        return out


class DeltaKmerForSequenceClassification(nn.Module):
    """Exact RC-invariant sequence classifier for NT-18 and Genomic Benchmarks."""

    def __init__(
        self,
        cfg: DeltaKmerConfig,
        num_labels: int,
        prefer_fla: bool = True,
        prefer_mamba_ssm: bool | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.backbone = DeltaKmerBackbone(
            cfg, prefer_fla=prefer_fla, prefer_mamba_ssm=prefer_mamba_ssm
        )
        self.classifier = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, num_labels),
        )

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.backbone.set_gradient_checkpointing(enabled)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        h_fwd, h_rc = self.backbone(input_ids)
        # Symmetric strand average before pooling guarantees exact RC invariance!
        h = 0.5 * (h_fwd + h_rc)  # [B, L, D]
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).to(h.dtype)
            pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        else:
            pooled = h.mean(dim=1)

        logits = self.classifier(pooled)
        out: dict[str, torch.Tensor] = {"logits": logits}
        if labels is not None:
            out["loss"] = F.cross_entropy(logits.float(), labels)
        return out
