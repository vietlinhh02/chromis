"""PyTorch verification tests: forward/backward, EXACT RC equivariance/invariance,
zero MLM leakage, chunked SSD correctness, gradient checkpointing, and 16k+ block-sparse sanity.

Run on Colab GPU (or any machine with PyTorch installed):
    pytest tests/test_model_torch.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from deltakmer.blocks import (  # noqa: E402
    HAS_FLA,
    BiAttentionMixer,
    ReferenceMamba2,
)
from deltakmer.config import (  # noqa: E402
    VALID_VARIANTS,
    DeltaKmerConfig,
    audit_ablation_param_budget,
    load_yaml_config,
)
from deltakmer.model import (  # noqa: E402
    DeltaKmerForMaskedLM,
    DeltaKmerForSequenceClassification,
    build_complement_token_map,
)
from deltakmer.rc_ple import extract_kmer_ids_batch  # noqa: E402
from deltakmer.tokenizer import A_ID, MASK_ID, T_ID, UNK_KMER_ID, DNATokenizer  # noqa: E402


def rc_batch(input_ids: torch.Tensor) -> torch.Tensor:
    comp = build_complement_token_map(8).to(input_ids.device)
    return torch.flip(comp[input_ids], dims=[1])


def _small_cfg(
    variant: str,
    gradient_checkpointing: bool = False,
    ple_injection_mode: str = "per_layer",
) -> DeltaKmerConfig:
    return DeltaKmerConfig(
        variant=variant,
        d_model=32,
        n_layers=4,
        n_heads=4,
        sparse_interval=4,
        sparse_block_size=16,
        sparse_top_k_blocks=2,
        ssm_d_state=16,
        ssm_expand=2,
        ssm_chunk_size=16,
        use_rc_ple=(variant == "deltakmer"),
        ple_injection_mode=ple_injection_mode,
        ple_k_values=[3, 6],
        ple_dim=16,
        gradient_checkpointing=gradient_checkpointing,
    )


def test_vectorized_kmer_matches_pure_python() -> None:
    tok = DNATokenizer()
    seqs = ["ACGTACGTNNNTATAAACG", "GGGCCTTAACGTACGTAAA"]
    ids = torch.tensor([tok.encode(s) for s in seqs], dtype=torch.long)
    for k in (3, 6):
        l_t, r_t = extract_kmer_ids_batch(ids, k)
        for b, s in enumerate(seqs):
            l_py, r_py = tok.extract_symmetric_kmer_ids(tok.encode(s), k)
            assert l_t[b].tolist() == l_py
            assert r_t[b].tolist() == r_py


def test_no_mlm_leakage_end_to_end_torch() -> None:
    """Mutating masked positions before placing MASK_ID MUST NOT change k-mer IDs or MLM logits."""
    torch.manual_seed(7)
    x1 = torch.randint(A_ID, T_ID + 1, (2, 64))
    x2 = x1.clone()
    mask_pos = [5, 19, 33, 47]
    for p in mask_pos:
        x2[:, p] = A_ID + ((x1[:, p] - A_ID + 1) % 4)
        x1[:, p] = MASK_ID
        x2[:, p] = MASK_ID

    for k in (3, 6):
        l1, r1 = extract_kmer_ids_batch(x1, k)
        l2, r2 = extract_kmer_ids_batch(x2, k)
        assert torch.equal(l1, l2)
        assert torch.equal(r1, r2)
        for p in mask_pos:
            assert (l1[:, p] == UNK_KMER_ID).all()
            assert (r1[:, p] == UNK_KMER_ID).all()

    model = DeltaKmerForMaskedLM(_small_cfg("deltakmer"), prefer_fla=False).eval()
    with torch.no_grad():
        logits1 = model(x1)["logits"]
        logits2 = model(x2)["logits"]
    assert torch.equal(logits1, logits2)


def test_mamba2_chunked_matches_step_recurrence() -> None:
    """Verify chunked SSD in ReferenceMamba2 matches exact token-by-token recurrence."""
    torch.manual_seed(11)
    layer = ReferenceMamba2(
        hidden_size=32, num_heads=4, d_state=16, expand=2, chunk_size=16
    ).eval()
    u = torch.randn(2, 37, 32)  # non-multiple of chunk_size=16

    with torch.no_grad():
        y_chunked = layer(u)

        # Compute exact step-by-step recurrence using the same projections/parameters
        bsz, seq_len, _ = u.shape
        proj = layer.in_proj(u)
        z, xBC, dt_raw = torch.split(
            proj, [layer.d_inner, layer.d_inner + 2 * layer.d_state, layer.num_heads], dim=-1
        )
        xBC = F.silu(layer.short_conv(xBC.transpose(1, 2))[..., :seq_len].transpose(1, 2))
        x, B_param, C_param = torch.split(xBC, [layer.d_inner, layer.d_state, layer.d_state], dim=-1)
        x = x.reshape(bsz, seq_len, layer.num_heads, layer.headdim)
        dt = F.softplus(dt_raw.float() + layer.dt_bias.float())
        A = -torch.exp(layer.A_log.float())

        h = torch.zeros((bsz, layer.num_heads, layer.headdim, layer.d_state), dtype=torch.float32)
        ys = []
        for t in range(seq_len):
            decay = torch.exp(dt[:, t] * A).unsqueeze(-1).unsqueeze(-1)
            xt = x[:, t].float() * dt[:, t].unsqueeze(-1)
            Bt = B_param[:, t].float()
            Ct = C_param[:, t].float()
            h = decay * h + torch.einsum("bhp,bn->bhpn", xt, Bt)
            yt = torch.einsum("bhpn,bn->bhp", h, Ct) + x[:, t].float() * layer.D.float().view(1, -1, 1)
            ys.append(yt)
        y_rec = torch.stack(ys, dim=1).reshape(bsz, seq_len, layer.d_inner)
        y_rec = layer.out_proj(layer.norm(y_rec.to(u.dtype) * F.silu(z)))

    max_diff = (y_chunked - y_rec).abs().max().item()
    assert max_diff < 1e-5, f"Chunked SSD diverges from exact recurrence: max_diff={max_diff}"


@pytest.mark.parametrize("variant", VALID_VARIANTS)
@pytest.mark.parametrize("seq_len", [37, 128])
def test_exact_rc_equivariance_mlm(variant: str, seq_len: int) -> None:
    """Verify f(RC(x)) == RC(f(x)) to < 1e-4 across ALL 5 variants & odd/even sequence lengths."""
    torch.manual_seed(0)
    cfg = _small_cfg(variant)
    model = DeltaKmerForMaskedLM(cfg, prefer_fla=False).eval()

    x = torch.randint(A_ID, T_ID + 1, (2, seq_len))
    x[:, 5] = MASK_ID
    x_rc = rc_batch(x)

    with torch.no_grad():
        logits = model(x)["logits"]            # [B, L, V]
        logits_rc = model(x_rc)["logits"]      # [B, L, V]

    comp = build_complement_token_map(cfg.vocab_size)
    expected_rc = torch.flip(logits.index_select(dim=-1, index=comp), dims=[1])
    max_diff = (logits_rc - expected_rc).abs().max().item()
    assert max_diff < 1e-4, f"RC equivariance violated for {variant} (L={seq_len}): max_diff={max_diff}"


@pytest.mark.parametrize("variant", VALID_VARIANTS)
def test_exact_rc_invariance_classifier(variant: str) -> None:
    """Verify exact RC invariance (< 1e-4) across ALL 5 variants with and without attention mask."""
    torch.manual_seed(1)
    cfg = _small_cfg(variant)
    clf = DeltaKmerForSequenceClassification(cfg, num_labels=2, prefer_fla=False).eval()

    x = torch.randint(A_ID, T_ID + 1, (2, 64))
    x_rc = rc_batch(x)
    mask = torch.ones_like(x)
    mask[0, -10:] = 0
    mask_rc = torch.flip(mask, dims=[1])

    with torch.no_grad():
        out = clf(x)["logits"]
        out_rc = clf(x_rc)["logits"]
        out_m = clf(x, attention_mask=mask)["logits"]
        out_m_rc = clf(x_rc, attention_mask=mask_rc)["logits"]

    max_diff = (out - out_rc).abs().max().item()
    max_diff_m = (out_m - out_m_rc).abs().max().item()
    assert max_diff < 1e-4, f"RC invariance violated for {variant}: max_diff={max_diff}"
    assert max_diff_m < 1e-4, f"Masked RC invariance violated for {variant}: max_diff={max_diff_m}"


@pytest.mark.parametrize("variant", VALID_VARIANTS)
def test_forward_backward_mlm_step(variant: str) -> None:
    """Verify forward/backward produces finite loss and finite gradients for ALL 5 variants."""
    torch.manual_seed(2)
    cfg = _small_cfg(variant)
    model = DeltaKmerForMaskedLM(cfg, prefer_fla=False)

    x = torch.randint(A_ID, T_ID + 1, (2, 64))
    labels = torch.full_like(x, -100)
    labels[:, 10:15] = x[:, 10:15]
    x[:, 10:15] = MASK_ID

    out = model(x, labels=labels)
    loss = out["loss"]
    assert torch.isfinite(loss), f"Non-finite loss for {variant}"
    loss.backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and all(g == g and g < float("inf") for g in grad_norms)


@pytest.mark.parametrize("variant", ["deltakmer", "bi_ssm"])
def test_gradient_checkpointing_matches_standard(variant: str) -> None:
    """Verify gradient_checkpointing=True matches standard forward & backward gradients."""
    torch.manual_seed(3)
    m_std = DeltaKmerForMaskedLM(_small_cfg(variant, gradient_checkpointing=False), prefer_fla=False)
    m_ckpt = DeltaKmerForMaskedLM(_small_cfg(variant, gradient_checkpointing=True), prefer_fla=False)
    m_ckpt.load_state_dict(m_std.state_dict())

    x = torch.randint(A_ID, T_ID + 1, (2, 64))
    labels = torch.full_like(x, -100)
    labels[:, 12:18] = x[:, 12:18]
    x[:, 12:18] = MASK_ID

    out_std = m_std(x, labels=labels)
    out_ckpt = m_ckpt(x, labels=labels)
    assert (out_std["logits"] - out_ckpt["logits"]).abs().max().item() < 1e-5
    assert abs(out_std["loss"].item() - out_ckpt["loss"].item()) < 1e-5

    out_std["loss"].backward()
    out_ckpt["loss"].backward()
    for (n1, p1), (_, p2) in zip(m_std.named_parameters(), m_ckpt.named_parameters()):
        assert (p1.grad is None) == (p2.grad is None), f"Grad presence mismatch at {n1}"
        if p1.grad is not None:
            diff = (p1.grad - p2.grad).abs().max().item()
            assert diff < 1e-4, f"Grad mismatch at {n1} for {variant}: {diff}"


@pytest.mark.parametrize("seq_len", [16384, 16387])
def test_block_sparse_long_context_memory_sanity(seq_len: int) -> None:
    """Verify O(N_b * K) block-sparse attention handles 16k+ bp cleanly in fwd/bwd with exact RC equivariance."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(4)
    mixer = BiAttentionMixer(
        d_model=64, n_heads=4, sparse=True, block_size=64, top_k_blocks=4
    ).to(device)

    h_fwd = torch.randn(1, seq_len, 64, device=device, requires_grad=True)
    h_rc = torch.randn(1, seq_len, 64, device=device, requires_grad=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    y_fwd, y_rc = mixer(h_fwd, h_rc)
    assert y_fwd.shape == (1, seq_len, 64)
    assert torch.isfinite(y_fwd).all() and torch.isfinite(y_rc).all()

    loss = (y_fwd.pow(2).mean() + y_rc.pow(2).mean())
    loss.backward()
    assert h_fwd.grad is not None and torch.isfinite(h_fwd.grad).all()
    assert h_rc.grad is not None and torch.isfinite(h_rc.grad).all()

    if device.type == "cuda":
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        # Naive O(N_b^2) [1, 4, 256, 256, 64, 16] gather backward would explode at 16k-32k;
        # O(N_b * K) + SDPA stays far below 1.0 GB for d_model=64.
        assert peak_gb < 1.0, f"Block-sparse peak VRAM too high at L={seq_len}: {peak_gb:.2f} GB"

    # Exact RC equivariance check at 16k+ bp
    mixer.eval()
    with torch.no_grad():
        yf1, yr1 = mixer(h_fwd.detach(), h_rc.detach())
        yf2, yr2 = mixer(torch.flip(h_rc.detach(), dims=[1]), torch.flip(h_fwd.detach(), dims=[1]))
    diff_f = (yf2 - torch.flip(yr1, dims=[1])).abs().max().item()
    diff_r = (yr2 - torch.flip(yf1, dims=[1])).abs().max().item()
    assert max(diff_f, diff_r) < 1e-4, f"16k+ RC equivariance violated: {max(diff_f, diff_r)}"


def _native_bf16_supported() -> bool:
    """Return True only for Ampere/Ada/Hopper+ GPUs with native bf16 (excludes T4 sm_75 emulation)."""
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    if major < 8:
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_FLA), reason="Requires CUDA + flash-linear-attention")
def test_fla_gated_deltanet_cuda_compatibility() -> None:
    """Verify BiGatedDeltaNetMixer runs cleanly with fla.layers.GatedDeltaNet on CUDA."""
    torch.manual_seed(5)
    cfg = DeltaKmerConfig(
        variant="deltakmer",
        d_model=64,
        n_layers=4,
        n_heads=2,  # head_dim = 32 (power of 2 for Triton kernels)
        sparse_interval=4,
        sparse_block_size=16,
        sparse_top_k_blocks=2,
        ple_dim=32,
    )
    dtype = torch.bfloat16 if _native_bf16_supported() else torch.float16
    model = DeltaKmerForMaskedLM(cfg, prefer_fla=True).cuda().to(dtype)
    x = torch.randint(A_ID, T_ID + 1, (2, 128), device="cuda")
    labels = torch.full_like(x, -100)
    labels[:, 10:20] = x[:, 10:20]
    x[:, 10:20] = MASK_ID

    out = model(x, labels=labels)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()

    model.eval()
    with torch.no_grad():
        logits = model(x)["logits"].float()
        logits_rc = model(rc_batch(x))["logits"].float()
    comp = build_complement_token_map(cfg.vocab_size).cuda()
    expected_rc = torch.flip(logits.index_select(dim=-1, index=comp), dims=[1])
    max_diff = (logits_rc - expected_rc).abs().max().item()
    # Allow bf16 tolerance (still tight, < 5e-3)
    assert max_diff < 5e-3, f"FLA CUDA bf16 RC equivariance error too large: {max_diff}"


@pytest.mark.parametrize("seq_len", [37, 128])
def test_ple_input_only_ablation_mode(seq_len: int) -> None:
    """Verify ple_injection_mode='input_only' injects RC-PLE only at layer 0, preserves exact
    RC equivariance/invariance (< 1e-4), zero MLM leakage, and clean fwd/bwd gradients."""
    torch.manual_seed(17)
    cfg = _small_cfg("deltakmer", ple_injection_mode="input_only")
    model = DeltaKmerForMaskedLM(cfg, prefer_fla=False)

    # Structural check: ONLY layer 0 owns rc_ple
    ple_flags = [layer.rc_ple is not None for layer in model.backbone.layers]
    assert ple_flags == [True, False, False, False]

    # Exact RC equivariance (< 1e-4)
    model.eval()
    x = torch.randint(A_ID, T_ID + 1, (2, seq_len))
    x[:, 5] = MASK_ID
    with torch.no_grad():
        logits = model(x)["logits"]
        logits_rc = model(rc_batch(x))["logits"]
    comp = build_complement_token_map(cfg.vocab_size)
    expected_rc = torch.flip(logits.index_select(dim=-1, index=comp), dims=[1])
    assert (logits_rc - expected_rc).abs().max().item() < 1e-4

    # Zero MLM leakage (mutate raw base before placing MASK_ID -> logits stay bit-identical)
    x_raw1 = torch.randint(A_ID, T_ID + 1, (2, seq_len))
    x_raw2 = x_raw1.clone()
    x_raw2[:, 5] = A_ID + ((x_raw1[:, 5] - A_ID + 1) % 4)
    x_raw1[:, 5] = MASK_ID
    x_raw2[:, 5] = MASK_ID
    with torch.no_grad():
        assert torch.equal(model(x_raw1)["logits"], model(x_raw2)["logits"])

    # Exact RC invariance on classifier
    clf = DeltaKmerForSequenceClassification(cfg, num_labels=2, prefer_fla=False).eval()
    with torch.no_grad():
        c_diff = (clf(x)["logits"] - clf(rc_batch(x))["logits"]).abs().max().item()
    assert c_diff < 1e-4

    # Forward + backward
    model.train()
    labels = torch.full_like(x, -100)
    labels[:, 5] = A_ID
    loss = model(x, labels=labels)["loss"]
    assert torch.isfinite(loss)
    loss.backward()
    assert model.backbone.layers[0].rc_ple.gate.grad is not None


@pytest.mark.parametrize("variant", VALID_VARIANTS)
def test_analytic_param_estimate_matches_torch_exact(variant: str) -> None:
    """Verify DeltaKmerConfig.estimate_parameters() matches actual PyTorch parameter counts exactly."""
    for mode in ("per_layer", "input_only"):
        if variant != "deltakmer" and mode == "input_only":
            continue
        cfg = _small_cfg(variant, ple_injection_mode=mode)
        model = DeltaKmerForMaskedLM(cfg, prefer_fla=False)
        actual = model.backbone.count_parameters()
        est = cfg.estimate_parameters(use_fla_deltanet=False)
        assert actual["total"] == est["total"], f"{variant}/{mode}: total {actual} vs {est}"
        assert actual["active_backbone"] == est["active_backbone"]
        assert actual["rc_ple"] == est["rc_ple"]


@pytest.mark.parametrize("cfg_name", ["ablation_25m.yaml", "pilot_8m.yaml"])
def test_ablation_variants_iso_active_params_torch(cfg_name: str) -> None:
    """Verify instantiated PyTorch models across all 5 ablation variants have <=3% active param spread."""
    repo_root = Path(__file__).resolve().parent.parent
    _, _, base_cfg, _ = load_yaml_config(repo_root / "configs" / cfg_name)
    report = audit_ablation_param_budget(base_cfg, max_spread_pct=3.0, use_fla_deltanet=False)
    assert report["within_budget"]

    actives = {}
    for variant in VALID_VARIANTS:
        _, _, cfg_v, _ = load_yaml_config(repo_root / "configs" / cfg_name)
        cfg_v.variant = variant
        cfg_v.__post_init__()
        model = DeltaKmerForMaskedLM(cfg_v, prefer_fla=False)
        counts = model.backbone.count_parameters()
        assert counts["active_backbone"] == report["variants"][variant]["active_backbone"]
        actives[variant] = counts["active_backbone"]

    spread_pct = 100.0 * (max(actives.values()) - min(actives.values())) / min(actives.values())
    assert spread_pct <= 3.0, f"{cfg_name} torch active param spread {spread_pct:.2f}% > 3%: {actives}"
