# Experiment Results Log — DeltaKmer

> **Rule**: Every metric recorded here MUST originate from an actual verified run log in `experiments/logs/`. Never record estimated or placeholder scores as real results.

## Current Status
- **Active Phase**: Phase 0 (Environment Setup & Smoke Test — Not Started)
- **Colab Units Spent**: `0.0 / 2500.0` (see `BUDGET_LEDGER.csv`)

---

## Phase 0: Environment & Correctness Verification
- [ ] Colab T4/L4 environment + `flash-linear-attention` Triton kernel check
- [ ] `pytest tests/test_model_torch.py` (exact RC-equivariance `< 1e-4`, zero MLM leakage)
- [ ] GRCh38 FASTA streaming pipeline check
- [ ] 200-step 5M smoke test (`configs/tiny_smoke.yaml`)

## Phase 1: 8M Pilot Comparison (L4)
| Run ID | Model | Params | Tokens (bp) | Val MLM Loss | Val PPL | 3-Task NT Avg MCC | Log File |
|--------|-------|--------|-------------|--------------|---------|-------------------|----------|
| *(pending)* | | | | | | | |

## Phase 2: Controlled 25M–30M Architecture Ablation (A100, Compute-Matched)
| ID | Model Variant | Active Params | PLE Params | Tokens (bp) | Val PPL (4k) | NT-18 Avg MCC | GB-8 Avg Acc | Throughput (kbp/s) |
|----|---------------|---------------|------------|-------------|--------------|---------------|--------------|--------------------|
| B1 | Dense-BiTransformer | — | 0 | — | — | — | — | — |
| B2 | Bi-SSM (Caduceus-like) | — | 0 | — | — | — | — | — |
| B3 | Pure-BiDeltaNet | — | 0 | — | — | — | — | — |
| B4 | Hybrid-BiDeltaNet-SA (3:1) | — | 0 | — | — | — | — | — |
| Ours | **DeltaKmer (3:1 + RC-PLE)** | — | — | — | — | — | — | — |

## Phase 3: Main Model (`DeltaKmer-60M`, Progressive Long-Context)
| Stage | Seq Len | Tokens (bp) | Val Loss | Val PPL | Checkpoint Backup |
|-------|---------|-------------|----------|---------|-------------------|
| Stage 1 | 4,096 | — | — | — | — |
| Stage 2 | 16,384 | — | — | — | — |
| Stage 3 | 32,768 | — | — | — | — |

## Phase 4: Full Downstream Benchmarks & Efficiency Scaling
- Nucleotide Transformer 18-task detailed table: *(pending)*
- Genomic Benchmarks 8-task detailed table: *(pending)*
- Long-Range VEP / Enhancer-Promoter benchmark: *(pending)*
- Throughput & Peak VRAM scaling (`1k → 131k` bp): *(pending)*
- RC-PLE Biological Motif Interpretability (top-20 6-mers per layer): *(pending)*
