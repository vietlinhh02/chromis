"""Core neural building blocks for DeltaKmer with exact Reverse-Complement (RC) equivariance."""

from __future__ import annotations

import inspect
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

try:
    from mamba_ssm import Mamba2 as Mamba2SSM
    HAS_MAMBA_SSM = True
except Exception:
    Mamba2SSM = None
    HAS_MAMBA_SSM = False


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

    def __init__(
        self,
        d_model: int,
        mlp_ratio: float = 2.667,
        hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        hidden = (
            int(hidden_dim)
            if hidden_dim is not None
            else int(math.ceil((d_model * mlp_ratio) / 64) * 64)
        )
        self.hidden_dim = hidden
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

    Implements the exact Gated DeltaNet recurrent update (Yang et al., 2025):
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
        qkv = self.qkv(x_conv).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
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

            # Exact gated delta rule: S_t = a_t S_{t-1} (I - b_t k_t k_t^T) + b_t v_t k_t^T
            state = at * state
            v_old = torch.einsum("bhde,bhe->bhd", state, kt)
            delta = (vt - v_old) * bt
            state = state + torch.einsum("bhd,bhe->bhde", delta, kt)
            ot = torch.einsum("bhde,bhe->bhd", state, qt)
            outs.append(ot.to(x.dtype))

        out = torch.stack(outs, dim=1).reshape(bsz, seq_len, dim)
        return self.out_proj(out * gate)


def _make_causal_deltanet(
    hidden_size: int,
    num_heads: int,
    layer_idx: int | None = None,
    prefer_fla: bool = True,
) -> nn.Module:
    head_dim = hidden_size // num_heads
    if (
        prefer_fla
        and HAS_FLA
        and FLAGatedDeltaNet is not None
        and torch.cuda.is_available()
        and head_dim >= 16
        and (head_dim % 8 == 0)
    ):
        # Explicitly pass head_dim and expand_v=1.0 so key_dim == value_dim == hidden_size
        # (fla.layers.GatedDeltaNet defaults to head_dim=256, expand_v=2!).
        candidate_kwargs = {
            "hidden_size": hidden_size,
            "expand_v": 1.0,
            "head_dim": head_dim,
            "num_heads": num_heads,
            "mode": "chunk",
            "use_gate": True,
            "use_short_conv": True,
            "layer_idx": layer_idx,
        }
        sig = inspect.signature(FLAGatedDeltaNet.__init__)
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if has_var_kw:
            kwargs = candidate_kwargs
        else:
            kwargs = {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}
        return FLAGatedDeltaNet(**kwargs)
    return ReferenceGatedDeltaNet(hidden_size=hidden_size, num_heads=num_heads)


def _call_deltanet(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    out = module(x.contiguous())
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

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        layer_idx: int | None = None,
        prefer_fla: bool = True,
    ) -> None:
        super().__init__()
        self.gdn_5to3 = _make_causal_deltanet(
            d_model, n_heads, layer_idx=layer_idx, prefer_fla=prefer_fla
        )
        self.gdn_3to5 = _make_causal_deltanet(
            d_model, n_heads, layer_idx=layer_idx, prefer_fla=prefer_fla
        )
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


class ReferenceMamba2(nn.Module):
    """Pure-PyTorch Chunked State-Space Duality (Mamba-2 / SSD) causal SSM layer.

    Implements the exact scalar-times-identity Mamba-2 recurrence (Gu & Dao, 2024):
        h_t = exp(dt_t * A) * h_{t-1} + B_t * (dt_t * x_t)
        y_t = C_t^T h_t + D * x_t
    using exact chunkwise parallel matmuls (intra-chunk 1-SS + inter-chunk state scan),
    running in O(L * (C + N)) time and O(L * (C + N)) memory without requiring CUDA compilation.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        d_state: int = 64,
        expand: int = 2,
        d_conv: int = 4,
        chunk_size: int = 64,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.d_state = d_state
        self.expand = expand
        self.d_inner = hidden_size * expand
        if self.d_inner % num_heads != 0:
            raise ValueError(
                f"d_inner ({self.d_inner}) must be divisible by num_heads ({num_heads})"
            )
        self.headdim = self.d_inner // num_heads
        self.chunk_size = chunk_size

        conv_dim = self.d_inner + 2 * d_state
        self.in_proj = nn.Linear(hidden_size, self.d_inner + conv_dim + num_heads, bias=False)
        self.short_conv = nn.Conv1d(
            conv_dim, conv_dim, kernel_size=d_conv, padding=d_conv - 1, groups=conv_dim
        )

        # Standard Mamba-2 log-uniform dt and A initialization
        dt_init = torch.exp(torch.linspace(math.log(0.001), math.log(0.1), num_heads))
        inv_dt = dt_init + torch.log(-torch.expm1(-dt_init))
        self.dt_bias = nn.Parameter(inv_dt)
        self.A_log = nn.Parameter(torch.log(torch.linspace(1.0, 16.0, num_heads)))
        self.D = nn.Parameter(torch.ones(num_heads))

        self.norm = RMSNorm(self.d_inner, eps=eps)
        self.out_proj = nn.Linear(self.d_inner, hidden_size, bias=False)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = u.shape
        if seq_len == 0:
            return u

        proj = self.in_proj(u)
        z, xBC, dt_raw = torch.split(
            proj, [self.d_inner, self.d_inner + 2 * self.d_state, self.num_heads], dim=-1
        )
        xBC = F.silu(self.short_conv(xBC.transpose(1, 2))[..., :seq_len].transpose(1, 2))
        x, B_param, C_param = torch.split(xBC, [self.d_inner, self.d_state, self.d_state], dim=-1)
        x = x.reshape(bsz, seq_len, self.num_heads, self.headdim)

        dt = F.softplus(dt_raw.float() + self.dt_bias.float())  # [B, L, H]
        A = -torch.exp(self.A_log.float())                      # [H], strictly negative
        dA = dt * A.view(1, 1, self.num_heads)                  # [B, L, H], <= 0
        x_scaled = x.float() * dt.unsqueeze(-1)                 # [B, L, H, P]
        B_f = B_param.float()                                   # [B, L, N]
        C_f = C_param.float()                                   # [B, L, N]

        c_len = min(self.chunk_size, seq_len)
        pad_len = (c_len - (seq_len % c_len)) % c_len
        if pad_len > 0:
            x_p = F.pad(x_scaled, (0, 0, 0, 0, 0, pad_len))
            B_p = F.pad(B_f, (0, 0, 0, pad_len))
            C_p = F.pad(C_f, (0, 0, 0, pad_len))
            dA_p = F.pad(dA, (0, 0, 0, pad_len))
        else:
            x_p, B_p, C_p, dA_p = x_scaled, B_f, C_f, dA

        padded_len = seq_len + pad_len
        n_chunks = padded_len // c_len

        x_c = x_p.reshape(bsz, n_chunks, c_len, self.num_heads, self.headdim)
        B_c = B_p.reshape(bsz, n_chunks, c_len, self.d_state)
        C_c = C_p.reshape(bsz, n_chunks, c_len, self.d_state)
        dA_c = dA_p.reshape(bsz, n_chunks, c_len, self.num_heads).permute(0, 1, 3, 2)  # [B, M, H, C]
        dA_cumsum = torch.cumsum(dA_c, dim=-1)

        # 1. Intra-chunk diagonal contribution (exact lower-triangular 1-semiseparable block)
        diff = dA_cumsum.unsqueeze(-1) - dA_cumsum.unsqueeze(-2)  # [B, M, H, C, C]
        triu_mask = torch.triu(
            torch.ones((c_len, c_len), device=u.device, dtype=torch.bool), diagonal=1
        )
        diff_safe = diff.masked_fill(triu_mask, 0.0).clamp(max=0.0)
        L_mat = torch.exp(diff_safe).masked_fill(triu_mask, 0.0)
        CB = torch.einsum("bmcn,bmsn->bmcs", C_c, B_c)  # [B, M, C, C]
        W_intra = L_mat * CB.unsqueeze(2)               # [B, M, H, C, C]
        Y_diag = torch.einsum("bmhcs,bmshp->bmchp", W_intra, x_c)

        # 2. Per-chunk final state summaries
        decay_to_end = torch.exp((dA_cumsum[..., -1:] - dA_cumsum).clamp(max=0.0))  # [B, M, H, C]
        x_decayed = x_c * decay_to_end.permute(0, 1, 3, 2).unsqueeze(-1)
        chunk_states = torch.einsum("bmchp,bmcn->bmhpn", x_decayed, B_c)  # [B, M, H, P, N]

        # 3. Inter-chunk recurrent state scan (only M = L / C steps)
        chunk_decay = torch.exp(dA_cumsum[..., -1].clamp(max=0.0))  # [B, M, H]
        prev_states_list = []
        h_state = torch.zeros(
            (bsz, self.num_heads, self.headdim, self.d_state),
            device=u.device,
            dtype=torch.float32,
        )
        for m in range(n_chunks):
            prev_states_list.append(h_state)
            h_state = chunk_decay[:, m].unsqueeze(-1).unsqueeze(-1) * h_state + chunk_states[:, m]
        prev_states = torch.stack(prev_states_list, dim=1)  # [B, M, H, P, N]

        # 4. Off-diagonal state-to-output projection
        decay_from_start = torch.exp(dA_cumsum.clamp(max=0.0))  # [B, M, H, C]
        Y_off = (
            torch.einsum("bmcn,bmhpn->bmchp", C_c, prev_states)
            * decay_from_start.permute(0, 1, 3, 2).unsqueeze(-1)
        )

        # 5. Combine + skip connection D + gated RMSNorm + out_proj
        Y = (Y_diag + Y_off).reshape(bsz, padded_len, self.num_heads, self.headdim)[:, :seq_len]
        Y = Y + x.float() * self.D.float().view(1, 1, self.num_heads, 1)
        Y = Y.reshape(bsz, seq_len, self.d_inner)
        Y = self.norm(Y.to(u.dtype) * F.silu(z))
        return self.out_proj(Y)


def _make_causal_ssm(
    hidden_size: int,
    num_heads: int,
    d_state: int = 64,
    expand: int = 2,
    chunk_size: int = 64,
    rms_norm_eps: float = 1e-6,
    prefer_mamba_ssm: bool = True,
) -> nn.Module:
    d_inner = hidden_size * expand
    headdim = d_inner // num_heads
    if (
        prefer_mamba_ssm
        and HAS_MAMBA_SSM
        and Mamba2SSM is not None
        and torch.cuda.is_available()
        and (d_inner % num_heads == 0)
        and headdim >= 16
        and (headdim % 8 == 0)
        and (d_state % 8 == 0)
    ):
        return Mamba2SSM(
            d_model=hidden_size,
            d_state=d_state,
            d_conv=4,
            expand=expand,
            headdim=headdim,
        )
    return ReferenceMamba2(
        hidden_size=hidden_size,
        num_heads=num_heads,
        d_state=d_state,
        expand=expand,
        chunk_size=chunk_size,
        eps=rms_norm_eps,
    )


class BiSSMMixer(nn.Module):
    """Exact RC-equivariant Bidirectional SSM / Mamba-2 mixer (Caduceus-PS baseline B2).

    Scans paired strands with biological 5'->3' (`ssm_5to3`) and 3'->5' (`ssm_3to5`)
    causal Mamba-2 blocks, guaranteeing exact RC equivariance for any sequence length L.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_state: int = 64,
        expand: int = 2,
        chunk_size: int = 64,
        rms_norm_eps: float = 1e-6,
        prefer_mamba_ssm: bool = True,
    ) -> None:
        super().__init__()
        self.ssm_5to3 = _make_causal_ssm(
            d_model,
            n_heads,
            d_state=d_state,
            expand=expand,
            chunk_size=chunk_size,
            rms_norm_eps=rms_norm_eps,
            prefer_mamba_ssm=prefer_mamba_ssm,
        )
        self.ssm_3to5 = _make_causal_ssm(
            d_model,
            n_heads,
            d_state=d_state,
            expand=expand,
            chunk_size=chunk_size,
            rms_norm_eps=rms_norm_eps,
            prefer_mamba_ssm=prefer_mamba_ssm,
        )
        self.out_mix = RCLinear(d_model, d_model, bias=False)

    def forward(self, h_fwd: torch.Tensor, h_rc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f_5to3 = self.ssm_5to3(h_fwd.contiguous())
        f_3to5 = self.ssm_3to5(torch.flip(h_fwd, dims=[1]).contiguous())
        out_fwd = f_5to3 + torch.flip(f_3to5, dims=[1])

        r_5to3 = self.ssm_5to3(torch.flip(h_rc, dims=[1]).contiguous())
        r_3to5 = self.ssm_3to5(h_rc.contiguous())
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
    """Bidirectional attention supporting both Dense SDPA (B1 baseline) and O(N_b * K) Block-Sparse Attention."""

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
        """Qwen-4 QSA-inspired Block-Sparse Bidirectional Attention in O(N_b * K) memory.

        Divides length L into blocks of size B. Each query block attends to:
          - Its own block + immediate left/right neighbors (local continuity), AND
          - Top-K highest-scoring global key blocks chosen via block-mean Q/K indexer.

        Uses 1D index_select + fused SDPA so an O(N_b^2) [B, H, N_b, N_b, blk, D] tensor
        is NEVER materialized in forward or backward passes.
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
        k_select = min(num_blocks, self.top_k_blocks + 3)
        if num_blocks <= k_select:
            return self._dense_attn(q, k, v)

        # Reshape into blocks: [B, H, N_b, blk, D] (reshape handles non-contiguous v cleanly)
        qb = q_p.reshape(bsz, n_heads, num_blocks, blk, head_dim)
        kb = k_p.reshape(bsz, n_heads, num_blocks, blk, head_dim)
        vb = v_p.reshape(bsz, n_heads, num_blocks, blk, head_dim)

        # Block-level coarse indexer in no_grad with query-block chunking
        with torch.no_grad():
            q_sum = qb.mean(dim=3)             # [B, H, N_b, D]
            k_sum = kb.mean(dim=3)             # [B, H, N_b, D]
            k_sum_t = k_sum.transpose(-1, -2)  # [B, H, D, N_b]
            scale = 1.0 / math.sqrt(head_dim)
            k_idx = torch.arange(num_blocks, device=q.device)
            q_chunk = 512
            top_idx_chunks = []
            for start in range(0, num_blocks, q_chunk):
                end = min(start + q_chunk, num_blocks)
                scores = torch.matmul(q_sum[:, :, start:end, :], k_sum_t) * scale
                q_idx = k_idx[start:end]
                local_mask = (q_idx[:, None] - k_idx[None, :]).abs() <= 1
                scores = scores.masked_fill(local_mask[None, None, :, :], float("inf"))
                top_idx_chunks.append(scores.topk(k=k_select, dim=-1).indices)
            top_idx = (
                torch.cat(top_idx_chunks, dim=2)
                if len(top_idx_chunks) > 1
                else top_idx_chunks[0]
            )  # [B, H, N_b, k_select]

        # Gather ONLY top-K blocks in O(N_b * K) memory via 1D index_select
        bh = bsz * n_heads
        kb_2d = kb.reshape(bh * num_blocks, blk * head_dim)
        vb_2d = vb.reshape(bh * num_blocks, blk * head_dim)
        offsets = torch.arange(bh, device=q.device, dtype=torch.long) * num_blocks
        linear_idx = (offsets[:, None] + top_idx.reshape(bh, num_blocks * k_select)).reshape(-1)

        k_sel = kb_2d.index_select(0, linear_idx).reshape(
            bsz, n_heads, num_blocks, k_select * blk, head_dim
        )
        v_sel = vb_2d.index_select(0, linear_idx).reshape(
            bsz, n_heads, num_blocks, k_select * blk, head_dim
        )

        # Fused SDPA per query block (no [B, H, N_b, blk, k_select * blk] logit matrix materialized)
        q_sdpa = qb.permute(0, 2, 1, 3, 4).reshape(bsz * num_blocks, n_heads, blk, head_dim)
        k_sdpa = k_sel.permute(0, 2, 1, 3, 4).reshape(
            bsz * num_blocks, n_heads, k_select * blk, head_dim
        )
        v_sdpa = v_sel.permute(0, 2, 1, 3, 4).reshape(
            bsz * num_blocks, n_heads, k_select * blk, head_dim
        )

        attn_mask: torch.Tensor | None = None
        if pad_len > 0:
            valid_pos = torch.arange(num_blocks * blk, device=q.device) < seq_len
            valid_blocks = valid_pos.view(num_blocks, blk)  # [N_b, blk]
            attn_mask = (
                valid_blocks[top_idx]
                .permute(0, 2, 1, 3, 4)
                .reshape(bsz * num_blocks, n_heads, 1, k_select * blk)
            )

        out_sdpa = F.scaled_dot_product_attention(
            q_sdpa, k_sdpa, v_sdpa, attn_mask=attn_mask, is_causal=False
        )
        out = (
            out_sdpa.reshape(bsz, num_blocks, n_heads, blk, head_dim)
            .permute(0, 2, 1, 3, 4)
            .reshape(bsz, n_heads, num_blocks * blk, head_dim)
        )
        return out[:, :, :seq_len, :]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        qkv = self.qkv(x).reshape(bsz, seq_len, 3, self.n_heads, self.head_dim)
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

    def __init__(
        self,
        cfg: DeltaKmerConfig,
        layer_idx: int,
        prefer_fla: bool = True,
        prefer_mamba_ssm: bool = True,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.mixer_type = cfg.layer_type(layer_idx)

        self.rc_ple = (
            RCPerLayerKmerEmbedding(cfg.ple_k_values, cfg.ple_dim, cfg.d_model)
            if cfg.layer_uses_rc_ple(layer_idx)
            else None
        )
        self.norm1 = RCRMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        if self.mixer_type == "deltanet":
            self.mixer: nn.Module = BiGatedDeltaNetMixer(
                cfg.d_model, cfg.n_heads, layer_idx=layer_idx, prefer_fla=prefer_fla
            )
        elif self.mixer_type == "bi_ssm":
            self.mixer = BiSSMMixer(
                cfg.d_model,
                cfg.n_heads,
                d_state=cfg.ssm_d_state,
                expand=cfg.ssm_expand,
                chunk_size=cfg.ssm_chunk_size,
                rms_norm_eps=cfg.rms_norm_eps,
                prefer_mamba_ssm=prefer_mamba_ssm,
            )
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
        self.mlp = RCSwiGLU(
            cfg.d_model, mlp_ratio=cfg.mlp_ratio, hidden_dim=cfg.mlp_hidden_dim()
        )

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
