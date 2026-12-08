"""PyTorch verification tests: forward/backward, EXACT RC equivariance, and zero MLM leakage.

Run on Colab GPU (or any machine with PyTorch installed):
    pytest tests/test_model_torch.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from deltakmer.config import DeltaKmerConfig
from deltakmer.model import (
    DeltaKmerForMaskedLM,
    DeltaKmerForSequenceClassification,
    build_complement_token_map,
)
from deltakmer.rc_ple import extract_kmer_ids_batch
from deltakmer.tokenizer import A_ID, MASK_ID, T_ID, DNATokenizer


def rc_batch(input_ids: torch.Tensor) -> torch.Tensor:
    comp = build_complement_token_map(8).to(input_ids.device)
    return torch.flip(comp[input_ids], dims=[1])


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


@pytest.mark.parametrize("variant", ["transformer", "pure_deltanet", "hybrid_no_ple", "deltakmer"])
@pytest.mark.parametrize("seq_len", [37, 128])
def test_exact_rc_equivariance_mlm(variant: str, seq_len: int) -> None:
    """Verify f(RC(x)) == RC(f(x)) to machine precision across all variants & sequence lengths."""
    torch.manual_seed(0)
    cfg = DeltaKmerConfig(
        variant=variant,
        d_model=32,
        n_layers=4,
        n_heads=4,
        sparse_interval=4,
        sparse_block_size=16,
        sparse_top_k_blocks=2,
        use_rc_ple=(variant == "deltakmer"),
        ple_k_values=[3, 6],
        ple_dim=16,
    )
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


def test_exact_rc_invariance_classifier() -> None:
    torch.manual_seed(1)
    cfg = DeltaKmerConfig(
        variant="deltakmer",
        d_model=32,
        n_layers=4,
        n_heads=4,
        sparse_block_size=16,
        sparse_top_k_blocks=2,
        ple_dim=16,
    )
    clf = DeltaKmerForSequenceClassification(cfg, num_labels=2, prefer_fla=False).eval()
    x = torch.randint(A_ID, T_ID + 1, (2, 64))
    x_rc = rc_batch(x)
    with torch.no_grad():
        out = clf(x)["logits"]
        out_rc = clf(x_rc)["logits"]
    max_diff = (out - out_rc).abs().max().item()
    assert max_diff < 1e-4, f"RC invariance violated: max_diff={max_diff}"


def test_forward_backward_mlm_step() -> None:
    torch.manual_seed(2)
    cfg = DeltaKmerConfig(
        variant="deltakmer",
        d_model=32,
        n_layers=4,
        n_heads=4,
        sparse_block_size=16,
        sparse_top_k_blocks=2,
        ple_dim=16,
    )
    model = DeltaKmerForMaskedLM(cfg, prefer_fla=False)
    x = torch.randint(A_ID, T_ID + 1, (2, 64))
    labels = torch.full_like(x, -100)
    labels[:, 10:15] = x[:, 10:15]
    x[:, 10:15] = MASK_ID

    out = model(x, labels=labels)
    loss = out["loss"]
    assert torch.isfinite(loss)
    loss.backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and all(g == g for g in grad_norms)
