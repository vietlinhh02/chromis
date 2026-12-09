"""Zero-dependency pure-Python unit tests for tokenizer, RC symmetry, config variants, and zero MLM leakage."""

from __future__ import annotations

import importlib.util
import random
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from deltakmer.config import (
    VALID_PLE_INJECTION_MODES,
    VALID_VARIANTS,
    DeltaKmerConfig,
    audit_ablation_param_budget,
    load_yaml_config,
)
from deltakmer.data import apply_mlm_mask_ids
from deltakmer.tokenizer import (
    MASK_ID,
    UNK_KMER_ID,
    DNATokenizer,
    kmer_id_to_str,
    rc_kmer_id,
    reverse_complement_str,
)


class TestDNATokenizerAndKmers(unittest.TestCase):
    def setUp(self) -> None:
        self.tok = DNATokenizer()

    def test_rc_roundtrip_and_involution(self) -> None:
        seq = "ACGTNNTGCAATATGCCCGGGTTT"
        ids = self.tok.encode(seq)
        rc_ids = self.tok.reverse_complement_ids(ids)
        self.assertEqual(self.tok.decode(rc_ids), reverse_complement_str(seq))
        self.assertEqual(self.tok.reverse_complement_ids(rc_ids), ids)

    def test_kmer_rc_id_matches_string_rc(self) -> None:
        for k in (3, 6):
            for sample_id in (1, 2, 17, 42, 4**k):
                s = kmer_id_to_str(sample_id, k)
                rc_s = kmer_id_to_str(rc_kmer_id(sample_id, k), k)
                self.assertEqual(rc_s, reverse_complement_str(s))
                self.assertEqual(rc_kmer_id(rc_kmer_id(sample_id, k), k), sample_id)

    def test_exact_symmetric_kmer_rc_equivariance_odd_and_even(self) -> None:
        rng = random.Random(1234)
        seq = "".join(rng.choice("ACGT") for _ in range(47))
        ids = self.tok.encode(seq)
        rc_ids = self.tok.reverse_complement_ids(ids)
        n = len(ids)

        for k in (3, 4, 5, 6):
            l_orig, r_orig = self.tok.extract_symmetric_kmer_ids(ids, k)
            l_rc, r_rc = self.tok.extract_symmetric_kmer_ids(rc_ids, k)
            for i in range(n):
                j = n - 1 - i
                # Left window of RC at j MUST equal RC of right window of orig at i, and vice versa!
                self.assertEqual(l_rc[j], rc_kmer_id(r_orig[i], k), f"Mismatch left k={k} i={i}")
                self.assertEqual(r_rc[j], rc_kmer_id(l_orig[i], k), f"Mismatch right k={k} i={i}")

    def test_no_mlm_leakage_through_kmer_windows(self) -> None:
        """CRITICAL: changing any masked base in the original sequence MUST NOT change
        any k-mer ID once MASK_ID is placed at masked positions."""
        seq1 = list("ACGTACGTACGTACGTACGTACGTACGTACGT")
        seq2 = list(seq1)
        mask_positions = [5, 14, 23]
        for p in mask_positions:
            seq2[p] = "T" if seq1[p] != "T" else "A"

        ids1 = self.tok.encode("".join(seq1))
        ids2 = self.tok.encode("".join(seq2))
        for p in mask_positions:
            ids1[p] = MASK_ID
            ids2[p] = MASK_ID

        for k in (3, 6):
            l1, r1 = self.tok.extract_symmetric_kmer_ids(ids1, k)
            l2, r2 = self.tok.extract_symmetric_kmer_ids(ids2, k)
            self.assertEqual(l1, l2)
            self.assertEqual(r1, r2)
            for p in mask_positions:
                self.assertEqual(l1[p], UNK_KMER_ID)
                self.assertEqual(r1[p], UNK_KMER_ID)

    def test_mlm_masking_leaves_specials_unmasked(self) -> None:
        ids = self.tok.encode("ACGTNNNACGTACGT")
        masked, labels = apply_mlm_mask_ids(ids, mask_prob=0.5, rng=random.Random(0))
        self.assertEqual(len(masked), len(ids))
        for i, orig in enumerate(ids):
            if orig == 2:  # N
                self.assertEqual(labels[i], -100)
                self.assertEqual(masked[i], 2)

    def test_config_layer_schedules_all_variants(self) -> None:
        self.assertEqual(
            VALID_VARIANTS,
            ("transformer", "bi_ssm", "pure_deltanet", "hybrid_no_ple", "deltakmer"),
        )
        expected = {
            "transformer": ["dense_attn"] * 8,
            "bi_ssm": ["bi_ssm"] * 8,
            "pure_deltanet": ["deltanet"] * 8,
            "hybrid_no_ple": ["deltanet", "deltanet", "deltanet", "sparse_attn"] * 2,
            "deltakmer": ["deltanet", "deltanet", "deltanet", "sparse_attn"] * 2,
        }
        for variant, sched in expected.items():
            cfg = DeltaKmerConfig(variant=variant, n_layers=8, sparse_interval=4, use_rc_ple=True)
            self.assertEqual([cfg.layer_type(i) for i in range(8)], sched)
            self.assertEqual(cfg.use_rc_ple, variant == "deltakmer")

        with self.assertRaises(ValueError):
            DeltaKmerConfig(variant="nonexistent_variant")

    def test_ple_injection_modes(self) -> None:
        self.assertEqual(VALID_PLE_INJECTION_MODES, ("per_layer", "input_only"))
        cfg_pl = DeltaKmerConfig(variant="deltakmer", n_layers=8, ple_injection_mode="per_layer")
        cfg_io = DeltaKmerConfig(variant="deltakmer", n_layers=8, ple_injection_mode="input_only")
        self.assertEqual([cfg_pl.layer_uses_rc_ple(i) for i in range(8)], [True] * 8)
        self.assertEqual([cfg_io.layer_uses_rc_ple(i) for i in range(8)], [True] + [False] * 7)

        est_pl = cfg_pl.estimate_parameters()
        est_io = cfg_io.estimate_parameters()
        self.assertEqual(est_pl["active_backbone"], est_io["active_backbone"])
        self.assertEqual(est_pl["rc_ple"], 8 * est_io["rc_ple"])

        with self.assertRaises(ValueError):
            DeltaKmerConfig(variant="deltakmer", ple_injection_mode="invalid_mode")

    def test_ablation_iso_active_param_budget_within_3pct(self) -> None:
        if importlib.util.find_spec("yaml") is None:
            self.skipTest("PyYAML not installed in local CPU environment")
        for cfg_name in ("ablation_25m.yaml", "pilot_8m.yaml"):
            _, _, model_cfg, _ = load_yaml_config(REPO_ROOT / "configs" / cfg_name)
            for use_fla in (False, True):
                report = audit_ablation_param_budget(
                    model_cfg, max_spread_pct=3.0, use_fla_deltanet=use_fla
                )
                self.assertTrue(
                    report["within_budget"],
                    f"{cfg_name} (fla={use_fla}) active param spread {report['spread_pct']}% > 3%: {report['variants']}",
                )
                self.assertLessEqual(report["spread_pct"], 3.0)

    def test_yaml_configs_load_cleanly(self) -> None:
        if importlib.util.find_spec("yaml") is None:
            self.skipTest("PyYAML not installed in local CPU environment")
        for name in (
            "tiny_smoke.yaml",
            "pilot_8m.yaml",
            "ablation_25m.yaml",
            "main_60m_long.yaml",
            "flagship_100m_long.yaml",
        ):
            path = REPO_ROOT / "configs" / name
            self.assertTrue(path.exists(), f"Missing config: {path}")
            exp_name, seed, model_cfg, train_cfg = load_yaml_config(path)
            self.assertTrue(exp_name)
            self.assertIsInstance(seed, int)
            self.assertEqual(model_cfg.d_model % model_cfg.n_heads, 0)
            self.assertGreater(train_cfg.seq_len, 0)
            if name == "pilot_8m.yaml":
                self.assertEqual(train_cfg.seq_len, 4096)
                self.assertEqual(model_cfg.d_model, 192)
            if name == "main_60m_long.yaml":
                self.assertTrue(model_cfg.gradient_checkpointing)
            if name == "flagship_100m_long.yaml":
                self.assertEqual(model_cfg.variant, "deltakmer")
                self.assertEqual(model_cfg.n_layers % 4, 0)
                self.assertEqual(model_cfg.d_model // model_cfg.n_heads, 64)
                self.assertEqual(model_cfg.sparse_block_size, 128)
                self.assertEqual(model_cfg.sparse_top_k_blocks, 8)
                self.assertEqual(model_cfg.ple_k_values, [3, 6])
                self.assertEqual(model_cfg.max_seq_len, 32768)
                self.assertTrue(model_cfg.gradient_checkpointing)
                self.assertTrue(train_cfg.bf16)
                for use_fla in (False, True):
                    est = model_cfg.estimate_parameters(use_fla_deltanet=use_fla)
                    self.assertGreaterEqual(est["active_backbone"], 95_000_000)
                    self.assertLessEqual(est["active_backbone"], 105_000_000)


if __name__ == "__main__":
    unittest.main()
