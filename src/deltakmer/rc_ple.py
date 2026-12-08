"""Reverse-Complement Equivariant Per-Layer k-mer Embeddings (RC-PLE).

Adapts Qwen 4's Per-Layer N-gram Embeddings (PLE) to DNA's 4-base alphabet with:
  1. Zero hash collisions (exact base-4 indexing: 4^3 = 64 codons, 4^6 = 4096 hexamers).
  2. Strict MLM anti-leakage (any k-mer touching [MASK]/N/PAD/boundary maps to padding_idx=0).
  3. Exact mathematical Reverse-Complement (RC) equivariance for both odd and even k.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tokenizer import A_ID, T_ID, UNK_KMER_ID, rc_kmer_id


def build_rc_kmer_lookup(k: int) -> torch.Tensor:
    """Return 1D tensor `rc_map` of shape [4^k + 1] where rc_map[id] = rc_kmer_id(id, k)."""
    size = (4 ** k) + 1
    return torch.tensor([rc_kmer_id(i, k) for i in range(size)], dtype=torch.long)


@torch.no_grad()
def extract_kmer_ids_batch(token_ids: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized PyTorch extraction of leak-free RC-symmetric k-mer IDs.

    Args:
        token_ids: LongTensor of shape [B, L].
        k: k-mer length (e.g., 3 or 6).

    Returns:
        (left_ids, right_ids): each LongTensor of shape [B, L] with values in [0, 4^k].
        For odd k, left_ids and right_ids are identical.
    """
    bsz, seq_len = token_ids.shape
    device = token_ids.device
    half = k // 2

    # Valid canonical bases are A(3), C(4), G(5), T(6) -> digits 0, 1, 2, 3
    valid = (token_ids >= A_ID) & (token_ids <= T_ID)
    digits = (token_ids - A_ID).clamp(min=0, max=3).to(torch.long)

    def _compute_shifted(pad_left: int, pad_right: int) -> torch.Tensor:
        if seq_len == 0:
            return torch.zeros((bsz, 0), dtype=torch.long, device=device)
        d_pad = F.pad(digits, (pad_left, pad_right), value=0)
        v_pad = F.pad(valid, (pad_left, pad_right), value=False)
        # Unfold into sliding windows of length k -> [B, L, k]
        d_win = d_pad.unfold(dimension=1, size=k, step=1)
        v_win = v_pad.unfold(dimension=1, size=k, step=1)
        all_valid = v_win.all(dim=-1)  # [B, L]
        powers = (4 ** torch.arange(k - 1, -1, -1, device=device, dtype=torch.long))
        ids = (d_win * powers).sum(dim=-1) + 1
        return torch.where(all_valid, ids, torch.full_like(ids, UNK_KMER_ID))

    if k % 2 == 1:
        centered = _compute_shifted(half, half)
        return centered, centered

    left_ids = _compute_shifted(half, half - 1)
    right_ids = _compute_shifted(half - 1, half)
    return left_ids, right_ids


class RCPerLayerKmerEmbedding(nn.Module):
    """Per-layer exact RC-equivariant multi-scale k-mer embedding injector.

    Given paired-strand hidden state H = [H_fwd, H_rc] of shape [B, L, 2, d_model],
    injects:
        H_fwd += gate * Proj(sum_k E_k(kmer(x)))
        H_rc  += gate * Proj(sum_k E_k(rc_kmer(x)))

    Proof of RC equivariance:
        Let RC(H)[i] = [H_rc[L-1-i], H_fwd[L-1-i]].
        Since kmer(RC(x))[L-1-i] == rc_kmer(x)[i] (symmetrized over left/right for even k),
        the injected deltas swap channels and reverse in exact lockstep with RC(H).
    """

    def __init__(self, k_values: list[int], ple_dim: int, d_model: int, gate_init: float = 0.05) -> None:
        super().__init__()
        self.k_values = list(k_values)
        self.tables = nn.ModuleDict()
        for k in self.k_values:
            num_entries = (4 ** k) + 1
            emb = nn.Embedding(num_entries, ple_dim, padding_idx=UNK_KMER_ID)
            nn.init.normal_(emb.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                emb.weight[UNK_KMER_ID].zero_()
            self.tables[str(k)] = emb
            self.register_buffer(f"rc_map_{k}", build_rc_kmer_lookup(k), persistent=False)

        self.proj = nn.Linear(ple_dim, d_model, bias=False)
        self.gate = nn.Parameter(torch.full((d_model,), gate_init))

    def forward(
        self,
        kmer_cache: dict[int, tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (delta_fwd, delta_rc), each of shape [B, L, d_model]."""
        fwd_acc: torch.Tensor | None = None
        rc_acc: torch.Tensor | None = None

        for k in self.k_values:
            left_ids, right_ids = kmer_cache[k]
            table = self.tables[str(k)]
            rc_map: torch.Tensor = getattr(self, f"rc_map_{k}")

            if k % 2 == 1:
                e_fwd = table(left_ids)
                e_rc = table(rc_map[left_ids])
            else:
                e_fwd = 0.5 * (table(left_ids) + table(right_ids))
                e_rc = 0.5 * (table(rc_map[left_ids]) + table(rc_map[right_ids]))

            fwd_acc = e_fwd if fwd_acc is None else (fwd_acc + e_fwd)
            rc_acc = e_rc if rc_acc is None else (rc_acc + e_rc)

        assert fwd_acc is not None and rc_acc is not None
        delta_fwd = self.proj(fwd_acc) * self.gate
        delta_rc = self.proj(rc_acc) * self.gate
        return delta_fwd, delta_rc
