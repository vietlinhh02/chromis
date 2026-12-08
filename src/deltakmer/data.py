"""DNA pretraining data utilities (FASTA chunking, synthetic smoke data, leak-free MLM masking)."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Iterator

from .tokenizer import A_ID, C_ID, DNATokenizer, G_ID, MASK_ID, T_ID


def iter_fasta_sequences(fasta_path: str | Path) -> Iterator[tuple[str, str]]:
    """Stream (header, sequence) pairs from an uncompressed FASTA file."""
    header: str | None = None
    chunks: list[str] = []
    with Path(fasta_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(chunks)
                header = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
        if header is not None:
            yield header, "".join(chunks)


def apply_mlm_mask_ids(
    token_ids: list[int],
    mask_prob: float = 0.15,
    rng: random.Random | None = None,
) -> tuple[list[int], list[int]]:
    """BERT-style 80/10/10 MLM masking on canonical bases {A, C, G, T}.

    Returns (masked_input_ids, labels) where unmasked positions have label -100.
    """
    r = rng or random
    canonical = (A_ID, C_ID, G_ID, T_ID)
    masked = list(token_ids)
    labels = [-100] * len(token_ids)

    for i, tok in enumerate(token_ids):
        if tok not in canonical:
            continue
        if r.random() < mask_prob:
            labels[i] = tok
            p = r.random()
            if p < 0.8:
                masked[i] = MASK_ID
            elif p < 0.9:
                masked[i] = r.choice(canonical)
            # else 10%: keep original token
    return masked, labels


def generate_synthetic_dna_batch(
    batch_size: int,
    seq_len: int,
    seed: int = 42,
) -> list[list[int]]:
    """Generate synthetic DNA sequences with embedded motifs for Phase 0 smoke testing."""
    rng = random.Random(seed)
    tok = DNATokenizer()
    motifs = ["TATAAA", "AATAAA", "GTAAGT", "CCAAT", "GGGCGG"]
    out = []
    for _ in range(batch_size):
        bases = [rng.choice("ACGT") for _ in range(seq_len)]
        # Plant periodic biological-like motifs so loss drops visibly during smoke tests
        for pos in range(32, seq_len - 16, 64):
            m = rng.choice(motifs)
            bases[pos : pos + len(m)] = list(m)
        out.append(tok.encode("".join(bases)))
    return out
