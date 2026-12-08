# Experiment Results Log — DeltaKmer

> **Scientific Integrity Rule**: Every numerical metric recorded here MUST originate strictly from an actual verified JSON run log in `experiments/logs/*.json`. Never fabricate, guess, or placeholder-fill fake experimental numbers. Not-yet-run metrics are marked explicitly as `TBD (pending Phase X)`.

## Current Status
- **Active Phase**: Phase 0 (Environment Setup & Smoke Test — Not Started)
- **Colab Units Spent**: `0.0 / 2500.0` (source of truth: `experiments/BUDGET_LEDGER.csv`)
- **Paper & Figures Sync**: Run `python3 scripts/make_figures.py` after each completed phase to regenerate `paper/generated_tables.tex` and `paper/figures/` strictly from `experiments/logs/*.json`.

---

## Phase 0: Environment & Correctness Verification (Cap: 30 units)
Expected log: `experiments/logs/phase0_smoke.json`

- [ ] Colab T4/L4 environment + `flash-linear-attention` Triton kernel check (`TBD (pending Phase 0)`)
- [ ] `pytest -v tests/test_model_torch.py` across all 5 variants: exact RC-equivariance `< 1e-4`, RC-invariance `< 1e-4`, zero MLM leakage (`TBD (pending Phase 0)`)
- [ ] GRCh38 FASTA streaming pipeline check (`scripts/prepare_grch38.py --chr22-only`) (`TBD (pending Phase 0)`)
- [ ] 200-step 5M smoke test (`configs/tiny_smoke.yaml`) (`TBD (pending Phase 0)`)
- [ ] Hugging Face checkpoint roundtrip (`scripts/hf_sync.py`) (`TBD (pending Phase 0)`)

---

## Phase 1: 8M Pilot Comparison (L4, Cap: 150 units)
Expected logs: `experiments/logs/train_pilot_*.json`, `experiments/logs/eval_nt3_*.json`

| Run ID | Model | Params | Tokens (bp) | Val MLM Loss | Val PPL | 3-Task NT Avg MCC | Log File |
|--------|-------|--------|-------------|--------------|---------|-------------------|----------|
| `pilot_transformer` | B1: Dense-BiTransformer | TBD (pending Phase 1) | TBD (pending Phase 1) | TBD (pending Phase 1) | TBD (pending Phase 1) | TBD (pending Phase 1) | `TBD (pending Phase 1)` |
| `pilot_deltakmer` | DeltaKmer (3:1 + RC-PLE) | TBD (pending Phase 1) | TBD (pending Phase 1) | TBD (pending Phase 1) | TBD (pending Phase 1) | TBD (pending Phase 1) | `TBD (pending Phase 1)` |

---

## Phase 2: Controlled Iso-Active Architecture Ablation (A100, <=0.65% Active Param Spread, Cap: 750 units)
Expected logs: `experiments/logs/train_ablation_<variant>.json`
*(Iso-active FFN matching verified in `2147981`: 21.24M–21.38M active params across B1–B4 & DeltaKmer; 0.65% spread, 0.84% with FLA.)*

| ID | Model Variant | Active Params | RC-PLE Params | Tokens (bp) | Val PPL (4k) | NT-18 Avg MCC | GB-8 Avg Acc | Throughput (kbp/s) |
|----|---------------|---------------|---------------|-------------|--------------|---------------|--------------|--------------------|
| B1 | `Dense-BiTransformer` | TBD (pending Phase 2) | 0 | TBD (pending Phase 2) | TBD (pending Phase 2) | TBD (pending Phase 2/4) | TBD (pending Phase 4) | TBD (pending Phase 2/4) |
| B2 | `Bi-SSM (Caduceus-like)` | TBD (pending Phase 2) | 0 | TBD (pending Phase 2) | TBD (pending Phase 2) | TBD (pending Phase 2/4) | TBD (pending Phase 4) | TBD (pending Phase 2/4) |
| B3 | `Pure-BiDeltaNet` | TBD (pending Phase 2) | 0 | TBD (pending Phase 2) | TBD (pending Phase 2) | TBD (pending Phase 2/4) | TBD (pending Phase 4) | TBD (pending Phase 2/4) |
| B4 | `Hybrid-BiDeltaNet-SA (3:1)` | TBD (pending Phase 2) | 0 | TBD (pending Phase 2) | TBD (pending Phase 2) | TBD (pending Phase 2/4) | TBD (pending Phase 4) | TBD (pending Phase 2/4) |
| B4+ | `DeltaKmer (input_only PLE)` | TBD (pending Phase 2) | TBD (pending Phase 2) | TBD (pending Phase 2) | TBD (pending Phase 2) | TBD (pending Phase 2/4) | TBD (pending Phase 4) | TBD (pending Phase 2/4) |
| **Ours** | **`DeltaKmer` (3:1 + per-layer RC-PLE)** | TBD (pending Phase 2) | TBD (pending Phase 2) | TBD (pending Phase 2) | TBD (pending Phase 2) | TBD (pending Phase 2/4) | TBD (pending Phase 4) | TBD (pending Phase 2/4) |

---

## Phase 3: Main Model (`DeltaKmer-60M`, Progressive Long-Context, Cap: 800 units)
Expected logs: `experiments/logs/train_deltakmer_60m*.json`

| Stage | Seq Len (bp) | Tokens (bp) | Val Loss | Val PPL | Checkpoint Backup |
|-------|--------------|-------------|----------|---------|-------------------|
| Stage 1 | 4,096 | TBD (pending Phase 3) | TBD (pending Phase 3) | TBD (pending Phase 3) | TBD (pending Phase 3) |
| Stage 2 | 16,384 | TBD (pending Phase 3) | TBD (pending Phase 3) | TBD (pending Phase 3) | TBD (pending Phase 3) |
| Stage 3 | 32,768 | TBD (pending Phase 3) | TBD (pending Phase 3) | TBD (pending Phase 3) | TBD (pending Phase 3) |

---

## Phase 4: Full Downstream Benchmarks, Efficiency & Interpretability (Cap: 450 units)

### 4.1 Nucleotide Transformer (18 Tasks, MCC), Genomic Benchmarks (8 Tasks), RC-Flip & Significance
Expected logs: `experiments/logs/eval_nt18_*.json`, `experiments/logs/eval_gb8_*.json`, `experiments/logs/compare_*.json`

| Model | NT Histone (10) | NT Promoter (3) | NT Enhancer (2) | NT Splice (3) | NT-18 Avg MCC | NT RC-Flip (%) | GB-8 Avg Acc | GB-8 Macro-F1 | GB RC-Flip (%) |
|-------|-----------------|-----------------|-----------------|---------------|---------------|----------------|--------------|---------------|----------------|
| `DeltaKmer-60M` | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) |

- **Paired Statistical Significance vs. Strongest Baseline** (`eval_downstream.py --compare-json`):
  - NT-18 Paired Bootstrap 95% CI: `TBD (pending Phase 4)` | Exact Wilcoxon $p$: `TBD (pending Phase 4)`
  - GB-8 Paired Bootstrap 95% CI: `TBD (pending Phase 4)` | Exact Wilcoxon $p$: `TBD (pending Phase 4)`

### 4.2 Long-Range Variant Effect Prediction (Zero-Shot Masked LLR AUROC)
Expected logs: `experiments/logs/eval_vep_*.json`

| Model Variant | 1,024 bp | 4,096 bp | 16,384 bp | 32,768 bp | Max `|Delta LLR_RC|` |
|---------------|----------|----------|-----------|-----------|----------------------|
| B1: `Dense-BiTransformer` | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) |
| B2: `Bi-SSM` | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) |
| B3: `Pure-BiDeltaNet` | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) |
| B4: `Hybrid-BiDeltaNet-SA` | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) |
| **`DeltaKmer`** | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) |

### 4.3 Systems Efficiency Scaling (`1k -> 131k` bp, NVIDIA A100)
Expected log: `experiments/logs/bench_efficiency.json` — format: `Throughput (kbp/s) / Peak VRAM (GB)`

| Model Variant | 1k bp | 4k bp | 16k bp | 32k bp | 64k bp | 131k bp |
|---------------|-------|-------|--------|--------|--------|---------|
| B1: `Dense-BiTransformer` | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) |
| B2: `Bi-SSM` | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) |
| B3: `Pure-BiDeltaNet` | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) |
| B4: `Hybrid-BiDeltaNet-SA` | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) |
| **`DeltaKmer`** | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) |

### 4.4 RC-PLE Biological Motif Enrichment & Causal Layer-Knockout Attribution
Expected log: `experiments/logs/motif_ple.json` (`analyze_kmer_ple.py --knockout-eval`)

| Layer Band | Mean `|gamma_l|` | Top-Weighted 6-mers | Matched Canonical Motifs | Enrichment p-value |
|------------|------------------|---------------------|--------------------------|--------------------|
| Early | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) |
| Middle | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) |
| Late | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) |

**Causal RC-PLE Knockout & Motif-Site Attribution** (Intact Loss: `TBD (pending Phase 4)` | Intact PPL: `TBD (pending Phase 4)`):

| Intervention | Delta MLM Loss | Rel. PPL Delta (%) | Motif-Site Delta Loss | BG-Site Delta Loss | Motif-vs-BG Excess Delta |
|--------------|----------------|--------------------|-----------------------|--------------------|--------------------------|
| All RC-PLE Gates | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) |
| 3-mer Tables Only | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) |
| 6-mer Tables Only | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) |
| Early-Layer Band | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) |
| Middle-Layer Band | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) |
| Late-Layer Band | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) |
