# Experiment Results Log — DeltaKmer

> **Scientific Integrity Rule**: Every numerical metric recorded here MUST originate strictly from an actual verified JSON run log in `experiments/logs/*.json`. Never fabricate, guess, or placeholder-fill fake experimental numbers. Not-yet-run metrics are marked explicitly as `TBD (pending Phase X)`.

## Current Status
- **Active Phase**: Phase 3A **COMPLETE (`DeltaKmer-60M` `4k -> 16k -> 32k` bp, `val_ppl=2.4377`)** & Phase 3A Exit Gate **PASSED**; Phase 4 Best-Paper Eval running in parallel (`60M` on A100 + SOTA/Ablations on L4)
- **Colab Units Spent**: `329.40 / 2500.0` ledger (`13.18%`; Phase 0 `0.63` + Phase 1 `20.78` + Phase 2 `143.76` + Phase 3 `134.55` + Phase 4 `29.68`; live `colab usage` remaining balance after Phase 3A: `225.35u`; source of truth: `experiments/BUDGET_LEDGER.csv`)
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

## Phase 1: 8M Pilot Comparison (PASSED — 20.78 / 150.0 units: 3.94 pretrain + 16.84 eval)
Source logs: `experiments/logs/train_phase1_summary.json`, `train_pilot_deltakmer_8m.json`, `train_pilot_transformer_8m.json`, `eval_pilot_deltakmer_8m_nt3.json`, `eval_pilot_transformer_8m_nt3.json`, `eval_pilot_nt3_compare_ft.json`, `eval_pilot_nt3_compare_lp.json`, `motif_pilot_deltakmer_8m.json`, and `experiments/BUDGET_LEDGER.csv`.

- **L4 Verification**: `pytest -v tests/test_model_torch.py` **37/37 PASSED** (`177.75s`, including `test_fla_gated_deltanet_cuda_compatibility` in native `bf16`).
- **Full GRCh38 Primary Assembly**: `3,088,269,832` total bp (`2,937,639,113` non-N bp; `682,035` valid 4,096-bp train chunks on chr1–19+X+Y, `25,360` val chunks on chr20–21, chr22 held out for test; prepared in `119.93s`).
- **Controlled Iso-Active Pretraining Setup**: `configs/pilot_8m.yaml`, `seq_len=4,096`, `bs=8 x ga=4 = 131,072 bp/step`, `500` steps (`65,536,000` bp = `65.54M` bp each), identical GRCh38 data & `seed=42`, native `bf16`, `0.66%` active backbone parameter spread (`8,465,616` vs. `8,409,792`), zero NaNs.

| Run ID | Model | Active / Total Params | Tokens (bp) | Val MLM Loss | Val PPL | Mean Thr. / Peak VRAM | NT-3 FT Avg MCC | NT-3 LP Avg MCC | RC-Flip Rate | Log File |
|--------|-------|-----------------------|-------------|--------------|---------|-----------------------|-----------------|-----------------|--------------|----------|
| `pilot_transformer_8m` | B1: `Dense-BiTransformer` | `8.41M / 8.41M` (`0` PLE) | `65.54M` | `1.18296` | `3.2640` | `67.88 kbp/s` / `7.215 GB` | `0.4283` (`0.7824` AUROC, `66.54%` Acc) | `0.4391` (`0.7906` AUROC) | `0.00%` | `experiments/logs/train_pilot_transformer_8m.json` |
| `pilot_deltakmer_8m` | **`DeltaKmer` (3:1 + RC-PLE, FLA 6/6)** | `8.47M / 10.70M` (`2.23M` PLE) | `65.54M` | **`1.10980`** | **`3.0337`** | `50.42 kbp/s` / `11.351 GB` | **`0.6188`** (**`0.8894`** AUROC, **`78.90%`** Acc) | **`0.4712`** (**`0.8074`** AUROC) | **`0.00%`** | `experiments/logs/train_pilot_deltakmer_8m.json` |

- **Val Trajectory (steps 100 → 200 → 300 → 400 → 500)**:
  - `pilot_deltakmer_8m` PPL: `3.3249 → 3.1366 → 3.0956 → 3.0722 → 3.0337` (already beats Transformer's final 500-step PPL `3.2640` by step 200 = `26.21M` bp, >2.5× pretraining sample efficiency; `-0.07316` val loss / `-0.2303` val PPL = `-7.06%` relative).
  - `pilot_transformer_8m` PPL: `3.5016 → 3.4057 → 3.3775 → 3.3326 → 3.2640`.
- **Per-Task NT-3 Pilot Evaluation** (3 seeds `42, 43, 44`, official `InstaDeepAI/nucleotide_transformer_downstream_tasks_revised` splits, zero test leakage, native `bf16` on L4):

| NT-3 Task | `pilot_deltakmer_8m` FT MCC (AUROC) | `pilot_transformer_8m` FT MCC (AUROC) | FT Delta MCC | `pilot_deltakmer_8m` LP MCC | `pilot_transformer_8m` LP MCC | RC-Flip Rate (Both) |
|-----------|-------------------------------------|---------------------------------------|--------------|-----------------------------|-------------------------------|---------------------|
| `promoter_all` | **`0.7032 ± 0.0062`** (`0.9321`) | `0.6828 ± 0.0169` (`0.9164`) | `+0.0205` | **`0.7000 ± 0.0070`** | `0.6964 ± 0.0047` | `0.00%` |
| `enhancers` | **`0.5043 ± 0.0145`** (`0.8307`) | `0.3930 ± 0.0472` (`0.7547`) | `+0.1113` | **`0.4563 ± 0.0030`** | `0.3755 ± 0.0053` | `0.00%` |
| `splice_sites_all` | **`0.6489 ± 0.0974`** (`0.9052`) | `0.2092 ± 0.0052` (`0.6762`) | `+0.4397` | **`0.2573 ± 0.0081`** | `0.2454 ± 0.0173` | `0.00%` |
| **Macro Avg** | **`0.6188`** (**`0.8894`**) | `0.4283` (`0.7824`) | **`+0.1905` (+44.5%)** | **`0.4712`** | `0.4391` | **`0.00%`** |

- **Statistical Significance (`eval_pilot_nt3_compare_ft.json` / `eval_pilot_nt3_compare_lp.json`)**:
  - Full Fine-Tuning: **3/3 wins**, mean diff **`+0.1905`**, paired bootstrap 95% CI `[+0.0205, +0.4397]`, `p_two_sided = 0.0355`, `p_one_sided_gt = 0.0001` (exact DP Wilcoxon `p_one_sided_gt = 0.125`, `p_two_sided = 0.25`, smallest possible for `n=3`); `max_rc_prob_abs_diff = 0.001834` (DeltaKmer) / `0.000379` (Transformer).
  - Linear Probe: **3/3 wins**, mean diff **`+0.0321`**, paired bootstrap 95% CI `[+0.0035, +0.0809]`, `p_two_sided = 0.0386`, `p_one_sided_gt = 0.0001`; `max_rc_prob_abs_diff = 1e-6` (both).
- **Pilot RC-PLE Interpretability & Causal Chr22 Knockout (`motif_pilot_deltakmer_8m.json`, 500-step 8M pilot)**:
  - Layer gate `mean_abs` grew from `0.05` init to `[0.0682, 0.0663, 0.0647, 0.0640, 0.0668, 0.0685, 0.0697, 0.0906]` (deepest layer highest).
  - Stage-specific 6-mer biological motif enrichment already emerged at 500 steps: early `gc_box` (`MW AUROC=0.7307, MW p=0.0253`), middle `kozak` (`FE=5.94x, MW AUROC=0.7970, MW p=0.0033, HG p=0.0410`), late `tata_box` (`FE=6.93x, MW AUROC=0.7392, MW p=0.0214, HG p=0.0302`).
  - Causal knockout on real held-out `chr22` (`128 x 1,024 bp`, intact loss `1.160254` / PPL `3.19075`, motif-site loss `1.095754`, bg-site loss `1.174957`): all-PLE knockout overall `delta_loss = -0.000009` (`-0.0009%` PPL) is near zero at 500 steps, while motif sites selectively degrade (`motif_site_delta_loss = +0.000417`, `bg_site_delta_loss = -0.000106`, **`motif_vs_bg_excess_delta = +0.000523`**; 3-mer-only excess `+0.000450`, 6-mer-only excess `+0.000065`).
- **HF Checkpoints Backed Up**: `your-hf-account/chromis-checkpoints/pilot/pilot_deltakmer_8m_final.pt`, `your-hf-account/chromis-checkpoints/pilot/pilot_transformer_8m_final.pt`.

---

## Phase 2: Controlled Iso-Active Architecture Ablation (PASSED — 6/6 Complete, 143.76 / 750.0 units ledger)
Source logs: `experiments/logs/train_phase2_calibration.json`, `train_ablation_deltakmer.json`, `train_ablation_b1_transformer.json`, `train_ablation_b2_bi_ssm.json`, `train_ablation_b3_pure_deltanet.json`, `train_ablation_b4_hybrid_no_ple.json`, `train_ablation_b4plus_input_ple.json`, `experiments/BUDGET_LEDGER.csv`.
*(Locked 6-way calibration verified in native `bf16`: `21.24M`–`21.42M` active backbone params [`0.82%` spread across all 6 variants], `4,096` bp, `262,144` bp/step, `1,000` steps = `262.14M` bp each, `seed=42`, full GRCh38 `train=chr1-19+X+Y`, `val=chr20-21`, `test=chr22` held out. Note: `b2_bi_ssm` logged `val_batches=128` vs `32`; all 6 checkpoints will be evaluated identically on held-out `chr22` test + NT-18 in Phase 4.)*

| ID | Model Variant | Active Params | RC-PLE Params | Tokens (bp) | Val Loss / Val PPL (4k) | NT-18 Avg MCC | GB-8 Avg Acc | Std. L4 Thr. (kbp/s, `grad_ckpt=True`) | Run Thr. (Hardware / GC) |
|----|---------------|---------------|---------------|-------------|-------------------------|---------------|--------------|-----------------------------------------|--------------------------|
| B1 | `Dense-BiTransformer` | `21.24M` | 0 | `262.14M` | `1.05501` / `2.8720` | TBD (pending Phase 4) | TBD (pending Phase 4) | `25.98` (`2.419 GB`) | `33.14` (L4, no-GC, `13.833 GB`) |
| B2 | `Bi-SSM (Caduceus-like)` | `21.38M` | 0 | `262.14M` | `1.03191` / `2.8064` (`val_batches=128`) | TBD (pending Phase 4) | TBD (pending Phase 4) | `5.47` (`5.962 GB`) | `7.02` (L4, no-GC, `14.374 GB`) |
| B3 | `Pure-BiDeltaNet` | `21.42M` | 0 | `262.14M` | `1.03670` / `2.8199` | TBD (pending Phase 4) | TBD (pending Phase 4) | `20.24` (`3.130 GB`) | `29.95` (L4, no-GC, `11.364 GB`) |
| B4 | `Hybrid-BiDeltaNet-SA (3:1)` | `21.37M` | 0 | `262.14M` | `1.03609` / `2.8182` | TBD (pending Phase 4) | TBD (pending Phase 4) | `20.01` (`3.098 GB`) | `29.08` (L4, no-GC, `11.147 GB`) |
| B4+ | `DeltaKmer (input_only PLE)` | `21.37M` | `0.57M` (`565.8k`) | `262.14M` | `1.03708` / `2.8210` | TBD (pending Phase 4) | TBD (pending Phase 4) | `19.89` (`3.107 GB`) | `52.76` (A100, GC, `3.108 GB`) |
| **Ours** | **`DeltaKmer` (3:1 + per-layer RC-PLE, FLA 9/9)** | **`21.37M`** (`28.16M` tot) | **`6.79M`** | **`262.14M`** | **`1.03565` / `2.8169`** | TBD (pending Phase 4) | TBD (pending Phase 4) | **`18.83`** (`3.373 GB`) | `19.80` mean / `27.08` no-GC (L4, `11.672 GB`) |

- **`ablation_deltakmer` Val Trajectory (`train_ablation_deltakmer.json`, zero NaNs)**: step 250 `1.12366` (`3.0761`) → step 500 `1.06439` (`2.8991`) → step 750 `1.04541` (`2.8446`) → **step 1,000 `1.03565` (`val_ppl = 2.8169`)** — beats `B1` (`2.8720`), `B3` (`2.8199`), `B4` (`2.8182`), and `B4+` (`2.8210`) under identical `val_batches=32`; HF: `your-hf-account/chromis-checkpoints/ablation/ablation_deltakmer_final.pt`.
- **`ablation_b3_pure_deltanet` Val Trajectory (`train_ablation_b3_pure_deltanet.json`, zero NaNs)**: step 250 `1.13099` (`3.0987`) → step 500 `1.06776` (`2.9089`) → step 750 `1.04604` (`2.8464`) → **step 1,000 `1.03670` (`val_ppl = 2.8199`)** (`29.95 kbp/s`, `11.364 GB` VRAM); HF: `your-hf-account/chromis-checkpoints/ablation/ablation_b3_pure_deltanet_final.pt`.
- **`ablation_b4plus_input_ple` Val Trajectory (`train_ablation_b4plus_input_ple.json`, zero NaNs, A100 `bf16`)**: step 250 `1.12371` (`3.0762`) → step 500 `1.06679` (`2.9060`) → step 750 `1.04539` (`2.8445`) → **step 1,000 `1.03708` (`val_ppl = 2.8210`)** — proving **per-layer `DeltaKmer` (`2.8169`) beats BOTH no-PLE `hybrid_no_ple` (`2.8182`) AND input-only `B4+` (`2.8210`)**; HF: `your-hf-account/chromis-checkpoints/ablation/ablation_b4plus_input_ple_final.pt`.
- **`ablation_b2_bi_ssm` Val Trajectory (`train_ablation_b2_bi_ssm.json`, zero NaNs, `bs=2 x ga=32`, no grad-ckpt, `val_batches=128`)**: step 250 `1.13119` (`3.0993`) → step 500 `1.06202` (`2.8922`) → step 750 `1.04112` (`2.8324`) → **step 1,000 `1.03191` (`val_ppl = 2.8064`)** (at `7.02 kbp/s` — `3.86×` slower training than DeltaKmer's `27.08 kbp/s` steady speed, and OOMs at 131k bp); HF: `your-hf-account/chromis-checkpoints/ablation/ablation_b2_bi_ssm_final.pt`.
- **`ablation_b4_hybrid_no_ple` Val Trajectory (`train_ablation_b4_hybrid_no_ple.json`, zero NaNs)**: step 250 `1.13991` (`3.1265`) → step 500 `1.06975` (`2.9146`) → step 750 `1.04808` (`2.8522`) → **step 1,000 `1.03609` (`val_ppl = 2.8182`)** (`DeltaKmer` consistently beats B4 across every eval checkpoint: `3.0761` vs `3.1265` at 250, `2.8991` vs `2.9146` at 500, `2.8446` vs `2.8522` at 750, `2.8169` vs `2.8182` at 1,000); HF: `your-hf-account/chromis-checkpoints/ablation/ablation_b4_hybrid_no_ple_final.pt`.
- **`ablation_b1_transformer` Val Trajectory (`train_ablation_b1_transformer.json`, zero NaNs)**: step 250 `1.21515` (`3.3708`) → step 500 `1.12935` (`3.0937`) → step 750 `1.07076` (`2.9176`) → **step 1,000 `1.05501` (`val_ppl = 2.8720`)** (`DeltaKmer` leads by **`-0.01936` val loss / `-0.0551` val PPL** at 262.14M bp and beats Transformer's final 1,000-step PPL by step 750); HF: `your-hf-account/chromis-checkpoints/ablation/ablation_b1_transformer_final.pt`.

---

## Phase 3: Main Model (`DeltaKmer-60M`, Progressive Long-Context on A100 — PASSED, 134.55 / 800.0 units ledger)
Source logs: `experiments/logs/train_phase3a_calibration.json`, `train_phase3a_summary.json`, `train_deltakmer_60m_stage1.json`, `train_deltakmer_60m_stage2.json`, `train_deltakmer_60m_stage3.json`, `experiments/BUDGET_LEDGER.csv` (NVIDIA A100-SXM4-40GB, `bf16`, FLA `12/12`, `--grad-checkpoint`, `65.23M` active / `13.97M` RC-PLE = `79.20M` total, `262,144 bp/step`, **`1,127,219,200` bp = `1.13B` bp cumulative across 4,300 steps**, zero NaNs).
- **A100 $O(L)$ Calibration**: `4,096 bp` -> `33.48 kbp/s` (`10.925 GB`); `16,384 bp` -> `33.44 kbp/s` (`10.927 GB`); `32,768 bp` -> `32.53 kbp/s` (`10.929 GB`).
- **Stage 1 Val Trajectory (`4,096 bp`, `589.82M bp`, zero NaNs)**: `3.0968 (250) -> 2.9000 (500) -> 2.8297 (750) -> 2.7949 (1000) -> 2.7588 (1250) -> 2.7315 (1500) -> 2.7136 (1750) -> 2.6997 (2000) -> 2.6913 (2250)`.
- **Stage 2 Val Trajectory (`16,384 bp`, `327.68M bp`, zero NaNs, zero shock from Stage 1)**: `2.6730 (250) -> 2.6568 (500) -> 2.6361 (750) -> 2.6263 (1000) -> 2.6179 (1250)`.
- **Stage 3 Val Trajectory (`32,768 bp`, `209.72M bp`, zero NaNs)**: `2.4552 (200) -> 2.4475 (400) -> 2.4425 (600) -> 2.4377 (800)`.

| Stage | Seq Len (bp) | Steps / Tokens (bp) | Peak / Min LR | Mean Thr. / Peak VRAM | Val Loss | Val PPL | Checkpoint Backup |
|-------|--------------|---------------------|---------------|-----------------------|----------|---------|-------------------|
| Stage 1 | 4,096 | `2,250` / `589.82M` | `4e-4` / `4e-5` | `30.15 kbp/s` / `11.218 GB` | `0.99003` | `2.6913` | `main_60m/stage1_4k_best.pt` |
| Stage 2 | 16,384 | `1,250` / `327.68M` | `2e-4` / `2e-5` | `30.33 kbp/s` / `11.821 GB` | `0.96236` | `2.6179` | `main_60m/stage2_16k_best.pt` |
| Stage 3 | 32,768 | `800` / `209.72M` | `1e-4` / `1e-5` | `28.82 kbp/s` / `11.823 GB` | **`0.89106`** | **`2.4377`** | `main_60m/deltakmer_60m_best.pt` + `final.pt` |

---

## Phase 4: Full Downstream Benchmarks, Efficiency & Interpretability (Cap: 450 units)

### 4.1 Nucleotide Transformer (18 Tasks, MCC), Genomic Benchmarks (8 Tasks), RC-Flip & Significance
Expected logs: `experiments/logs/eval_sota_*_nt18.json`, `eval_nt18_*.json`, `eval_gb8_*.json`, `compare_*.json`

| Model | NT Histone (10) | NT Promoter (3) | NT Enhancer (2) | NT Splice (3) | NT-18 Avg MCC | NT RC-Flip (%) | GB-8 Avg Acc | GB-8 Macro-F1 | GB RC-Flip (%) |
|-------|-----------------|-----------------|-----------------|---------------|---------------|----------------|--------------|---------------|----------------|
| `NTv2-50M` (3-seed LP) | `0.4670` | `0.7125` | `0.4604` | `0.4482` | `0.5041` | `20.95%` (`max_pdiff=0.8640`) | — | — | — |
| `DNABERT-2-117M` (3-seed LP) | `0.4743` | `0.6952` | `0.4579` | `0.5253` | `0.5178` | `15.90%` (`max_pdiff=0.9496`) | — | — | — |
| `HyenaDNA-32k` (3-seed LP) | `0.4655` | `0.7213` | `0.4540` | `0.3934` | `0.4949` | `19.13%` (`max_pdiff=0.9953`) | — | — | — |
| `Caduceus-PS-131k` (3-seed LP) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | — | — | — |
| `DeltaKmer-60M` | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) |

- **Paired Statistical Significance vs. Strongest Baseline** (`eval_downstream.py --compare-json`):
  - NT-18 Paired Bootstrap 95% CI: `TBD (pending Phase 4)` | Exact Wilcoxon $p$: `TBD (pending Phase 4)`
  - GB-8 Paired Bootstrap 95% CI: `TBD (pending Phase 4)` | Exact Wilcoxon $p$: `TBD (pending Phase 4)`

### 4.2 Long-Range Variant Effect Prediction (Zero-Shot Masked LLR AUROC)
Source logs: `experiments/logs/eval_sota_*_vep.json` (LRB `variant_effect_pathogenic_clinvar` & `variant_effect_causal_eqtl`, 500 variants/task, mean AUROC across tasks reported below; `Max |Delta LLR_RC|` across evaluated contexts).

| Model Variant | 1,024 bp | 4,096 bp | 16,384 bp | 32,768 bp | Max `|Delta LLR_RC|` |
|---------------|----------|----------|-----------|-----------|----------------------|
| `NTv2-50M` (`eval_sota_ntv2_50m_vep.json`) | `0.511` (`0.492` ClinVar / `0.529` eQTL) | `0.528` (`0.504` / `0.551`) | `MAXLEN` (`>2048` tok) | `MAXLEN` (`>2048` tok) | `5.278` nats |
| `DNABERT-2-117M` (`eval_sota_dnabert2_117m_vep.json`) | `0.513` (`0.486` / `0.540`) | `0.504` (`0.461` / `0.546`) | `0.523` (`0.475` / `0.571`) | `0.476*` (`0.476` ClinVar; eQTL OOM) | `23.538` nats |
| `HyenaDNA-32k` (`eval_sota_hyenadna_32k_vep.json`) | `0.517` (`0.515` / `0.518`) | `0.520` (`0.522` / `0.518`) | `0.526` (`0.538` / `0.514`) | `0.510` (`0.509` / `0.510`) | `7.029` nats |
| `Caduceus-PS-131k` (`eval_sota_caduceus_ps_131k_vep.json`) | `0.513` (`0.505` / `0.521`) | `0.514` (`0.505` / `0.522`) | `0.516` (`0.507` / `0.524`) | `0.517` (`0.509` / `0.524`) | `0.125` (`bf16`) |
| B1: `Dense-BiTransformer` | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) |
| B2: `Bi-SSM` | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) |
| B3: `Pure-BiDeltaNet` | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) |
| B4: `Hybrid-BiDeltaNet-SA` | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) |
| **`DeltaKmer`** | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) | TBD (pending Phase 4) |

### 4.3 Systems Efficiency Scaling (`1k -> 131k` bp, NVIDIA L4 22 GB, COMPLETED — 2.99 units)
Source logs: `experiments/logs/bench_efficiency_gc.json` (`--grad-checkpoint`, primary Table 4) and `experiments/logs/bench_efficiency.json` (no gradient checkpointing), `configs/ablation_25m.yaml` (~21.3M active params), `batch_size=1`, native `bf16`, FLA `0.6.1` active, `warmup=2`, `iters=6`. Format: **`Throughput (kbp/s) / Peak VRAM (GB)`**.

| Model Variant | 1k bp | 4k bp | 16k bp | 32k bp | 64k bp | 131k bp |
|---------------|-------|-------|--------|--------|--------|---------|
| B1: `Dense-BiTransformer` | `4.73 / 0.22` | `18.69 / 0.36` | `16.50 / 1.14` | `10.20 / 2.19` | `6.00 / 4.28` | `3.30 / 8.45` (`39,659.9 ms`) |
| B2: `Bi-SSM` (chunked SSD) | `1.14 / 0.33` | `2.28 / 0.81` | `3.13 / 2.91` | `1.81 / 5.72` | `0.94 / 11.35` | `OOM` |
| B3: `Pure-BiDeltaNet` | `1.63 / 0.24` | `6.49 / 0.45` | `21.64 / 1.49` | `18.43 / 2.89` | `16.69 / 5.68` | `16.41 / 11.26` (`7,985.8 ms`) |
| B4: `Hybrid-BiDeltaNet-SA` | `1.92 / 0.24` | `7.55 / 0.45` | `22.83 / 1.48` | `19.44 / 2.86` | `17.69 / 5.62` | `17.39 / 11.14` (`7,536.3 ms`) |
| **`DeltaKmer` (Ours)** | **`1.81 / 0.29`** | **`7.07 / 0.51`** | **`21.77 / 1.60`** | **`18.43 / 3.06`** | **`16.69 / 6.00`** | **`16.25 / 11.86`** (`8,064.0 ms`) |

- **Key Scaling Findings (`bench_efficiency_gc.json`)**:
  - **`DeltaKmer` vs. `Dense-BiTransformer`**: **`4.92×` faster at 131k bp** (`16.25` vs. `3.30 kbp/s`; `8,064.0 ms` vs. `39,659.9 ms`), `2.78×` at 65k bp, `1.81×` at 32k bp, `1.32×` at 16k bp.
  - **Exact Linear $O(L)$ VRAM Scaling**: `DeltaKmer` peak VRAM scales cleanly `1.60 -> 3.06 -> 6.00 -> 11.86 GB` as context doubles `16k -> 32k -> 65k -> 131k` bp.
  - **3:1 Sparse Attention & RC-PLE Overhead**: At 131k bp, `Hybrid-no-PLE` (`17.39 kbp/s`, `11.14 GB`) is `6.0%` faster than `Pure-BiDeltaNet` (`16.41 kbp/s`), and adding full `k={3,6}` RC-PLE (`DeltaKmer`) adds only **`7.0%` latency** (`6.6%` throughput) and **`6.5%` VRAM** overhead.
- **No-Gradient-Checkpointing OOM Thresholds (`bench_efficiency.json`, 22 GB L4)**:
  - `Bi-SSM` OOMs at `16k` bp; `Pure-BiDeltaNet`, `Hybrid-no-PLE`, and `DeltaKmer` (`28.35 kbp/s`, `11.26 GB` at `16k` vs. Transformer `22.19 kbp/s` = `1.28×` faster) OOM at `32k` bp; `Dense-BiTransformer` (`13.45 kbp/s`, `13.68 GB` at `32k`) OOMs at `65k` bp. Gradient checkpointing thus unlocks an **`8×` context extension (`16k -> 131k` bp)** for `DeltaKmer`.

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
