"""Zero-dependency pure-Python unit tests for tokenizer, RC symmetry, and zero MLM leakage."""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from deltakmer.config import DeltaKmerConfig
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
        rng = random.Random(7)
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

    def test_config_layer_schedule(self) -> None:
        cfg = DeltaKmerConfig(variant="deltakmer", n_layers=8, sparse_interval=4)
        types = [cfg.layer_type(i) for i in range(8)]
        self.assertEqual(
            types,
            ["deltanet", "deltanet", "deltanet", "sparse_attn"] * 2,
        )


if __name__ == "__main__":
    unittest.main()
