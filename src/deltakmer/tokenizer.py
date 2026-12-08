"""Single-nucleotide DNA tokenizer, exact RC transform, and leak-free RC-symmetric k-mer indexing."""

from __future__ import annotations

from typing import Sequence

PAD_ID = 0
MASK_ID = 1
N_ID = 2
A_ID = 3
C_ID = 4
G_ID = 5
T_ID = 6
BOS_ID = 7

BASE_TO_ID = {
    "A": A_ID, "a": A_ID,
    "C": C_ID, "c": C_ID,
    "G": G_ID, "g": G_ID,
    "T": T_ID, "t": T_ID,
    "N": N_ID, "n": N_ID,
}
ID_TO_BASE = {
    PAD_ID: "<PAD>",
    MASK_ID: "<MASK>",
    N_ID: "N",
    A_ID: "A",
    C_ID: "C",
    G_ID: "G",
    T_ID: "T",
    BOS_ID: "<BOS>",
}

# Exact nucleotide complement mapping on token IDs (A<->T, C<->G; specials invariant)
COMPLEMENT_ID_MAP = {
    PAD_ID: PAD_ID,
    MASK_ID: MASK_ID,
    N_ID: N_ID,
    A_ID: T_ID,
    C_ID: G_ID,
    G_ID: C_ID,
    T_ID: A_ID,
    BOS_ID: BOS_ID,
}

# Base-4 digit mapping for exact k-mer indexing: A=0, C=1, G=2, T=3 (so complement(d) = 3 - d!)
TOKEN_TO_BASE4 = {A_ID: 0, C_ID: 1, G_ID: 2, T_ID: 3}
BASE4_TO_CHAR = "ACGT"
UNK_KMER_ID = 0  # Reserved for out-of-bounds, N, PAD, or ANY window overlapping [MASK]


def reverse_complement_str(seq: str) -> str:
    comp = str.maketrans("ACGTNacgtn", "TGCANtgcan")
    return seq.translate(comp)[::-1]


def kmer_id_to_str(kmer_id: int, k: int) -> str:
    """Convert 1-based exact k-mer ID back to DNA string (0 -> '<UNK/MASK>')."""
    if kmer_id == UNK_KMER_ID:
        return "<UNK>"
    val = kmer_id - 1
    chars = []
    for _ in range(k):
        chars.append(BASE4_TO_CHAR[val & 3])
        val >>= 2
    return "".join(reversed(chars))


def rc_kmer_id(kmer_id: int, k: int) -> int:
    """Exact reverse-complement of a 1-based k-mer ID (0 stays 0)."""
    if kmer_id == UNK_KMER_ID:
        return UNK_KMER_ID
    val = kmer_id - 1
    rc_val = 0
    for _ in range(k):
        base = val & 3
        comp_base = 3 - base  # A(0)<->T(3), C(1)<->G(2)
        rc_val = (rc_val << 2) | comp_base
        val >>= 2
    return rc_val + 1


class DNATokenizer:
    """Exact single-nucleotide DNA tokenizer with exact RC and leak-free k-mer indexing."""

    vocab_size: int = 8

    def encode(self, seq: str) -> list[int]:
        return [BASE_TO_ID.get(ch, N_ID) for ch in seq]

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(ID_TO_BASE.get(int(i), "N") for i in ids)

    def reverse_complement_ids(self, ids: Sequence[int]) -> list[int]:
        return [COMPLEMENT_ID_MAP.get(int(i), N_ID) for i in reversed(ids)]

    def extract_symmetric_kmer_ids(self, ids: Sequence[int], k: int) -> tuple[list[int], list[int]]:
        """Extract leak-free RC-symmetric k-mer IDs for every position i in [0, L).

        - For odd k (e.g., k=3): left_ids == right_ids, centered at [i - k//2, ..., i + k//2].
        - For even k (e.g., k=6):
            left_ids[i]  covers [i - k//2,     ..., i + k//2 - 1]
            right_ids[i] covers [i - k//2 + 1, ..., i + k//2]
          Under reverse-complement (i -> L-1-i):
            left_ids(rc(x))[L-1-i]  == rc_kmer_id(right_ids(x)[i], k)
            right_ids(rc(x))[L-1-i] == rc_kmer_id(left_ids(x)[i], k)
          Averaging E(left_ids) and E(right_ids) guarantees EXACT RC equivariance!

        - Anti-leakage guarantee: if ANY token in the k-mer window is not in {A, C, G, T}
          (including MASK_ID, PAD_ID, N_ID, BOS_ID, or out-of-bounds), the k-mer ID is 0.
        """
        n = len(ids)
        half = k // 2

        def _window_id(start: int) -> int:
            end = start + k
            if start < 0 or end > n:
                return UNK_KMER_ID
            val = 0
            for pos in range(start, end):
                b = TOKEN_TO_BASE4.get(int(ids[pos]))
                if b is None:
                    return UNK_KMER_ID
                val = (val << 2) | b
            return val + 1

        if k % 2 == 1:
            centered = [_window_id(i - half) for i in range(n)]
            return centered, centered

        left_ids = [_window_id(i - half) for i in range(n)]
        right_ids = [_window_id(i - half + 1) for i in range(n)]
        return left_ids, right_ids
