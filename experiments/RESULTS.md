# Experiment Results Log — DeltaKmer

> **Scientific Integrity Rule**: Every numerical metric recorded here MUST originate strictly from an actual verified JSON run log in `experiments/logs/*.json`. Never fabricate, guess, or placeholder-fill fake experimental numbers. Not-yet-run metrics are marked explicitly as `TBD (pending Phase X)`.

## Current Status
- **Active Phase**: Phase 1 (8M Pilot on Colab L4 — Approved & In Progress; **Phase 0 Exit Gate PASSED**)
- **Colab Units Spent**: `0.63 / 2500.0` (`0.63 / 30.0` Phase 0; source of truth: `experiments/BUDGET_LEDGER.csv`)
- **Paper & Figures Sync**: Run `python3 scripts/make_figures.py` after each completed phase to regenerate `paper/generated_tables.tex` and `paper/figures/` strictly from `experiments/logs/*.json`.

---

## Phase 0: Environment & Correctness Verification (PASSED — 0.63 / 30.0 units)
Source logs: `experiments/logs/phase0_smoke.json`, `experiments/logs/train_phase0_smoke_5m.json`, `experiments/BUDGET_LEDGER.csv` (`phase0_t4_smoke`, 18.8 min Tesla T4 `sm_75`, 14.56 GB, PyTorch `2.14.1+cu130`, CUDA `13.0`, Triton `3.8.0`, `fla` `0.6.1`, `pytest` `9.2.0`).

- [x] **Colab T4 environment + `flash-linear-attention` Triton kernel check**: `fp16` PASS (`12.20s` incl. JIT, output `[2, 128, 128]`, 3-tuple; DeltaKmer wrapper `fp16` finite loss `2.0471`). `bf16` & `fp32` timed out (`>60s`) on T4 `sm_75` because PyTorch 2.14 reports emulated bf16 (`bf16_native_supported=false`); gated on native Ampere/Ada+ (`major >= 8`) in `train_pretrain.py` so T4 uses `fp16`+`GradScaler` and L4/A100 uses native `bf16`.
- [x] **Unit tests & exact RC verification**:
  - `tests/test_tokenizer_pure.py`: **9/9 PASSED** (`0.06s`, including zero MLM leakage and iso-active param spread `<= 0.65%`).
  - `tests/test_model_torch.py` (core suite): **36/36 PASSED** (`22.06s`; `test_fla_gated_deltanet_cuda_compatibility` timed out on T4 emulated bf16 and was subsequently patched to gate bf16 on `major >= 8`).
  - **Exact CUDA fp32 RC verification (`L=128`)** — ALL 5 variants PASS (`< 1e-4`):

| Variant | `rc_equivariance_max_diff` | `rc_invariance_max_diff` | `< 1e-4` |
|---------|----------------------------|--------------------------|----------|
| `transformer` | `0.0` | `2.24e-08` (`2.235e-8`) | PASS |
| `bi_ssm` | `0.0` | `1.49e-08` (`1.490e-8`) | PASS |
| `pure_deltanet` | `0.0` | `7.45e-09` (`7.451e-9`) | PASS |
| `hybrid_no_ple` | `0.0` | `7.45e-09` (`7.451e-9`) | PASS |
| `deltakmer` | `0.0` | `1.49e-08` (`1.490e-8`) | PASS |

- [x] **200-step 5M smoke test (`configs/tiny_smoke.yaml`, `deltakmer`, `fp16` AMP, FLA 6/6 layers active)**:
  - Params: `5,967,456` backbone (`3,769,952` active + `2,197,504` RC-PLE; `5,968,480` incl. `1,024` LM head), `3,276,800` tokens seen, `nan_detected: false`, peak VRAM `1.95 GB`, `14.56 kbp/s` mean (`19.53 kbp/s` at step 200), wall time `169.5s`.
  - Loss progression: Step 1 train `2.16328` (PPL `8.6996`) -> Val step 50 `1.31827` (PPL `3.7369`) -> Val step 100 `1.31346` (PPL `3.7190`) -> Val step 150 `1.30547` (PPL `3.6894`) -> **Val step 200 `1.30031` (PPL `3.6704`)**.
  - 5-step `--resume`: PASS (`returncode=0`, `17.67s`).
- [x] **GRCh38 FASTA/memmap pipeline check (`scripts/prepare_grch38.py --chr22-only`)**: PASS (`2.22s`, `50,818,468` total bp, `39,159,777` non-N bp, `GC=47.004%`, `test.bin` + `test.fa` + `manifest.json`).
- [x] **Hugging Face checkpoint roundtrip (`your-hf-account/chromis-checkpoints`, `smoke/phase0_metrics.json`)**: PASS (`upload=1.2s`, `download=0.7s`, exact SHA256 `2ae7b1d5...`).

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
