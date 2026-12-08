"""Core neural building blocks for DeltaKmer with exact Reverse-Complement (RC) equivariance."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DeltaKmerConfig
from .rc_ple import RCPerLayerKmerEmbedding

try:
    from fla.layers import GatedDeltaNet as FLAGatedDeltaNet
    HAS_FLA = True
except Exception:
    FLAGatedDeltaNet = None
    HAS_FLA = False


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class RCRMSNorm(nn.Module):
    """Shared-weight RMSNorm over paired (h_fwd, h_rc) strand states."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = RMSNorm(dim, eps=eps)

    def forward(self, h_fwd: torch.Tensor, h_rc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.norm(h_fwd), self.norm(h_rc)


class RCLinear(nn.Module):
    """Exact RC-equivariant cross-strand linear layer:
        out_fwd = W_self(h_fwd) + W_cross(h_rc)
        out_rc  = W_self(h_rc)  + W_cross(h_fwd)
    """

    def __init__(self, in_dim: int, out_dim: int, bias: bool = False) -> None:
        super().__init__()
        self.w_self = nn.Linear(in_dim, out_dim, bias=bias)
        self.w_cross = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, h_fwd: torch.Tensor, h_rc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out_fwd = self.w_self(h_fwd) + self.w_cross(h_rc)
        out_rc = self.w_self(h_rc) + self.w_cross(h_fwd)
        return out_fwd, out_rc


class RCSwiGLU(nn.Module):
    """Exact RC-equivariant SwiGLU feed-forward network with cross-strand coupling."""

    def __init__(self, d_model: int, mlp_ratio: float = 2.667) -> None:
        super().__init__()
        hidden = int(math.ceil((d_model * mlp_ratio) / 64) * 64)
        self.gate_proj = RCLinear(d_model, hidden, bias=False)
        self.up_proj = RCLinear(d_model, hidden, bias=False)
        self.down_proj = RCLinear(hidden, d_model, bias=False)

    def forward(self, h_fwd: torch.Tensor, h_rc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        g_f, g_r = self.gate_proj(h_fwd, h_rc)
        u_f, u_r = self.up_proj(h_fwd, h_rc)
        act_f = F.silu(g_f) * u_f
        act_r = F.silu(g_r) * u_r
        return self.down_proj(act_f, act_r)


class ReferenceGatedDeltaNet(nn.Module):
    """Pure-PyTorch fallback implementation of causal Gated DeltaNet for CPU testing.

    Implements the delta-rule recurrent update:
        S_t = alpha_t * S_{t-1} @ (I - beta_t * k_t k_t^T) + beta_t * v_t k_t^T
        o_t = (S_t @ q_t) * silu(g_t)
    On CUDA with `flash-linear-attention` installed, `BiGatedDeltaNetMixer` uses
    `fla.layers.GatedDeltaNet` (fast Triton chunkwise kernel) automatically.
    """

    def __init__(self, hidden_size: int, num_heads: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.alpha_proj = nn.Linear(hidden_size, num_heads, bias=True)
        self.beta_proj = nn.Linear(hidden_size, num_heads, bias=True)
        self.gate_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.short_conv = nn.Conv1d(
            hidden_size, hidden_size, kernel_size=4, padding=3, groups=hidden_size
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        # Causal depthwise conv1d
        x_conv = self.short_conv(x.transpose(1, 2))[..., :seq_len].transpose(1, 2)
        qkv = self.qkv(x_conv).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # [B, L, H, D]
        q = F.normalize(q, p=2, dim=-1)
        k = F.normalize(k, p=2, dim=-1)

        alpha = torch.sigmoid(self.alpha_proj(x_conv))  # [B, L, H]
        beta = torch.sigmoid(self.beta_proj(x_conv))    # [B, L, H]
        gate = F.silu(self.gate_proj(x))

        state = torch.zeros(
            (bsz, self.num_heads, self.head_dim, self.head_dim),
            device=x.device,
            dtype=torch.float32,
        )
        outs = []
        for t in range(seq_len):
            qt = q[:, t].float()               # [B, H, D]
            kt = k[:, t].float()               # [B, H, D]
            vt = v[:, t].float()               # [B, H, D]
            at = alpha[:, t].float().unsqueeze(-1).unsqueeze(-1)
            bt = beta[:, t].float().unsqueeze(-1)

            # Delta rule: retrieve old value at kt, update with residual
            v_old = torch.einsum("bhde,bhe->bhd", state, kt)
            delta = (vt - v_old) * bt
            state = at * state + torch.einsum("bhd,bhe->bhde", delta, kt)
            ot = torch.einsum("bhde,bhe->bhd", state, qt)
            outs.append(ot.to(x.dtype))

        out = torch.stack(outs, dim=1).reshape(bsz, seq_len, dim)
        return self.out_proj(out * gate)


def _make_causal_deltanet(hidden_size: int, num_heads: int, prefer_fla: bool = True) -> nn.Module:
    if prefer_fla and HAS_FLA and torch.cuda.is_available():
        return FLAGatedDeltaNet(
            hidden_size=hidden_size,
            num_heads=num_heads,
            mode="chunk",
            use_gate=True,
            use_short_conv=True,
        )
    return ReferenceGatedDeltaNet(hidden_size=hidden_size, num_heads=num_heads)


def _call_deltanet(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    out = module(x)
    if isinstance(out, tuple):
        return out[0]
    return out


class BiGatedDeltaNetMixer(nn.Module):
    """Exact RC-equivariant Bidirectional Gated DeltaNet sequence mixer.

    Uses two biological strand-oriented causal Gated DeltaNet operators:
      - `gdn_5to3`: scans in biological 5'->3' direction (forward on h_fwd, flipped on h_rc)
      - `gdn_3to5`: scans in biological 3'->5' direction (flipped on h_fwd, forward on h_rc)

    Under RC(h_fwd, h_rc) = (flip(h_rc), flip(h_fwd)), outputs transform identically:
        out_fwd(RC(h)) == flip(out_rc(h))
        out_rc(RC(h))  == flip(out_fwd(h))
    """

    def __init__(self, d_model: int, n_heads: int, prefer_fla: bool = True) -> None:
        super().__init__()
        self.gdn_5to3 = _make_causal_deltanet(d_model, n_heads, prefer_fla=prefer_fla)
        self.gdn_3to5 = _make_causal_deltanet(d_model, n_heads, prefer_fla=prefer_fla)
        self.out_mix = RCLinear(d_model, d_model, bias=False)

    def forward(self, h_fwd: torch.Tensor, h_rc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Forward strand: 5'->3' is normal order, 3'->5' is flipped
        f_5to3 = _call_deltanet(self.gdn_5to3, h_fwd)
        f_3to5 = _call_deltanet(self.gdn_3to5, torch.flip(h_fwd, dims=[1]))
        out_fwd = f_5to3 + torch.flip(f_3to5, dims=[1])

        # Reverse-complement strand: 5'->3' is flipped order, 3'->5' is normal order
        r_5to3 = _call_deltanet(self.gdn_5to3, torch.flip(h_rc, dims=[1]))
        r_3to5 = _call_deltanet(self.gdn_3to5, h_rc)
        out_rc = torch.flip(r_5to3, dims=[1]) + r_3to5

        return self.out_mix(out_fwd, out_rc)


def _apply_rope(x: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """Apply 1D rotary positional embeddings to x of shape [B, H, L, D]."""
    _, _, seq_len, head_dim = x.shape
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [L, D/2]
    cos = freqs.cos().to(x.dtype)[None, None, :, :]
    sin = freqs.sin().to(x.dtype)[None, None, :, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class _SingleStrandAttention(nn.Module):
    """Bidirectional attention supporting both Dense SDPA (B1 baseline) and Block-Sparse Global Attention (QSA-style)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        sparse: bool = True,
        block_size: int = 64,
        top_k_blocks: int = 4,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.sparse = sparse
        self.block_size = block_size
        self.top_k_blocks = top_k_blocks

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def _dense_attn(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return F.scaled_dot_product_attention(q, k, v, is_causal=False)

    def _block_sparse_attn(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Qwen-4 QSA-inspired Block-Sparse Bidirectional Attention.

        Divides length L into blocks of size B. Each query block attends to:
          - Its own block + immediate left/right neighbors (local continuity), AND
          - Top-K highest-scoring global key blocks chosen via block-mean Q/K indexer.
        Falls back to dense SDPA automatically when num_blocks <= top_k_blocks + 3.
        """
        bsz, n_heads, seq_len, head_dim = q.shape
        blk = self.block_size
        pad_len = (blk - (seq_len % blk)) % blk
        if pad_len > 0:
            q_p = F.pad(q, (0, 0, 0, pad_len))
            k_p = F.pad(k, (0, 0, 0, pad_len))
            v_p = F.pad(v, (0, 0, 0, pad_len))
        else:
            q_p, k_p, v_p = q, k, v

        num_blocks = q_p.shape[2] // blk
        if num_blocks <= self.top_k_blocks + 3:
            return self._dense_attn(q, k, v)

        # Reshape into blocks: [B, H, N_b, blk, D]
        qb = q_p.view(bsz, n_heads, num_blocks, blk, head_dim)
        kb = k_p.view(bsz, n_heads, num_blocks, blk, head_dim)
        vb = v_p.view(bsz, n_heads, num_blocks, blk, head_dim)

        # Block-level coarse indexer via mean-pooled Q/K summaries
        q_sum = qb.mean(dim=3)  # [B, H, N_b, D]
        k_sum = kb.mean(dim=3)  # [B, H, N_b, D]
        block_scores = torch.matmul(q_sum, k_sum.transpose(-1, -2)) / math.sqrt(head_dim)

        # Guarantee local window (self + left/right neighbor) is always selected
        idx = torch.arange(num_blocks, device=q.device)
        local_mask = (idx[:, None] - idx[None, :]).abs() <= 1  # [N_b, N_b]
        block_scores = block_scores.masked_fill(local_mask[None, None, :, :], float("inf"))

        k_select = min(num_blocks, self.top_k_blocks + 3)
        top_idx = block_scores.topk(k=k_select, dim=-1).indices  # [B, H, N_b, k_select]

        # Gather selected key & value blocks: [B, H, N_b, k_select, blk, D]
        gather_idx = top_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, -1, blk, head_dim)
        kb_exp = kb.unsqueeze(2).expand(-1, -1, num_blocks, -1, -1, -1)
        vb_exp = vb.unsqueeze(2).expand(-1, -1, num_blocks, -1, -1, -1)
        k_sel = torch.gather(kb_exp, dim=3, index=gather_idx).reshape(
            bsz, n_heads, num_blocks, k_select * blk, head_dim
        )
        v_sel = torch.gather(vb_exp, dim=3, index=gather_idx).reshape(
            bsz, n_heads, num_blocks, k_select * blk, head_dim
        )

        # Exact attention within selected blocks
        attn_logits = torch.matmul(qb, k_sel.transpose(-1, -2)) / math.sqrt(head_dim)
        if pad_len > 0:
            # Mask out padded tail positions in the final block
            valid_pos = torch.arange(num_blocks * blk, device=q.device) < seq_len
            valid_blocks = valid_pos.view(num_blocks, blk)  # [N_b, blk]
            sel_valid = valid_blocks[top_idx].reshape(bsz, n_heads, num_blocks, 1, k_select * blk)
            attn_logits = attn_logits.masked_fill(~sel_valid, float("-inf"))

        attn_weights = F.softmax(attn_logits.float(), dim=-1).to(q.dtype)
        out = torch.matmul(attn_weights, v_sel).reshape(bsz, n_heads, num_blocks * blk, head_dim)
        return out[:, :, :seq_len, :]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)  # each [B, H, L, D]
        q = _apply_rope(q)
        k = _apply_rope(k)
        out = self._block_sparse_attn(q, k, v) if self.sparse else self._dense_attn(q, k, v)
        out = out.transpose(1, 2).reshape(bsz, seq_len, dim)
        return self.out_proj(out)


class BiAttentionMixer(nn.Module):
    """Exact RC-equivariant Bidirectional Attention (Dense or Block-Sparse).

    Processes h_fwd in normal order and h_rc in flipped biological 5'->3' order
    through the shared attention operator, then flips h_rc back and applies RCLinear.
    This guarantees exact RC equivariance for ANY sequence length L and block-sparse pattern!
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        sparse: bool = True,
        block_size: int = 64,
        top_k_blocks: int = 4,
    ) -> None:
        super().__init__()
        self.attn = _SingleStrandAttention(
            d_model=d_model,
            n_heads=n_heads,
            sparse=sparse,
            block_size=block_size,
            top_k_blocks=top_k_blocks,
        )
        self.out_mix = RCLinear(d_model, d_model, bias=False)

    def forward(self, h_fwd: torch.Tensor, h_rc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out_fwd = self.attn(h_fwd)
        out_rc = torch.flip(self.attn(torch.flip(h_rc, dims=[1])), dims=[1])
        return self.out_mix(out_fwd, out_rc)


class DeltaKmerBlock(nn.Module):
    """Single DeltaKmer layer: optional RC-PLE injection -> Sequence Mixer -> RC-SwiGLU."""

    def __init__(self, cfg: DeltaKmerConfig, layer_idx: int, prefer_fla: bool = True) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.mixer_type = cfg.layer_type(layer_idx)

        self.rc_ple = (
            RCPerLayerKmerEmbedding(cfg.ple_k_values, cfg.ple_dim, cfg.d_model)
            if cfg.use_rc_ple
            else None
        )
        self.norm1 = RCRMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        if self.mixer_type == "deltanet":
            self.mixer: nn.Module = BiGatedDeltaNetMixer(cfg.d_model, cfg.n_heads, prefer_fla=prefer_fla)
        elif self.mixer_type == "sparse_attn":
            self.mixer = BiAttentionMixer(
                cfg.d_model,
                cfg.n_heads,
                sparse=True,
                block_size=cfg.sparse_block_size,
                top_k_blocks=cfg.sparse_top_k_blocks,
            )
        else:
            self.mixer = BiAttentionMixer(cfg.d_model, cfg.n_heads, sparse=False)

        self.norm2 = RCRMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.mlp = RCSwiGLU(cfg.d_model, mlp_ratio=cfg.mlp_ratio)

    def forward(
        self,
        h_fwd: torch.Tensor,
        h_rc: torch.Tensor,
        kmer_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.rc_ple is not None and kmer_cache is not None:
            d_fwd, d_rc = self.rc_ple(kmer_cache)
            h_fwd = h_fwd + d_fwd
            h_rc = h_rc + d_rc

        nf, nr = self.norm1(h_fwd, h_rc)
        mf, mr = self.mixer(nf, nr)
        h_fwd = h_fwd + mf
        h_rc = h_rc + mr

        nf2, nr2 = self.norm2(h_fwd, h_rc)
        ff, fr = self.mlp(nf2, nr2)
        h_fwd = h_fwd + ff
        h_rc = h_rc + fr
        return h_fwd, h_rc
