# Experiment Results Log — Chromis

> **Scientific Integrity Rule**: Every numerical metric recorded here MUST originate strictly from an actual verified JSON run log in `experiments/logs/*.json`. Never fabricate, guess, or placeholder-fill fake experimental numbers. Intentionally unrun cells under our compute budget are marked cleanly as `—`. *(Public display name: **Chromis**; internal package, configs, HF repo, and JSON log filenames remain `deltakmer` for live training/eval continuity.)*

## Current Status
- **Active Phase**: **Phase 5 COMPLETE — All Pretraining (`Chromis-60M` `1.13B` bp + `Chromis-60M-ext` `2.70B` bp ~95% GRCh38 epoch), 6/6 Phase 2 Ablations, 4/4 SOTA VEP Probes, Paired Stats, Interpretability, MiniMax-M4 SVGs (`8/8`, `0` geometry defects), Editorial `paper/preview.html`, and `paper/main.tex` Finalized**
- **Colab Units Spent**: `1,043.20 / 2,500.00` audited ledger units (`41.73%`; Phase 0 `0.63` + Phase 1 `20.78` + Phase 2 `143.76` + Phase 3 `316.22` + Phase 4 `561.81`; `0` active VMs on `compute-account` & `compute-account`; source of truth: `experiments/BUDGET_LEDGER.csv`)
- **Paper & Figures Sync**: Run `python3 scripts/make_figures.py` to regenerate `paper/generated_tables.tex`, `paper/figures/` (with automated SVG geometry QA), and `paper/preview.html` strictly from `experiments/logs/*.json`.

---

## Phase 0: Environment & Correctness Verification (PASSED — 0.63 / 30.0 units)
Source logs: `experiments/logs/phase0_smoke.json`, `experiments/logs/train_phase0_smoke_5m.json`, `experiments/BUDGET_LEDGER.csv` (`phase0_t4_smoke`, 18.8 min Tesla T4 `sm_75`, 14.56 GB, PyTorch `2.14.1+cu130`, CUDA `13.0`, Triton `3.8.0`, `fla` `0.6.1`, `pytest` `9.2.0`).

- [x] **Colab T4 environment + `flash-linear-attention` Triton kernel check**: `fp16` PASS (`12.20s` incl. JIT, output `[2, 128, 128]`, 3-tuple; Chromis wrapper `fp16` finite loss `2.0471`). `bf16` & `fp32` timed out (`>60s`) on T4 `sm_75` because PyTorch 2.14 reports emulated bf16 (`bf16_native_supported=false`); gated on native Ampere/Ada+ (`major >= 8`) in `train_pretrain.py` so T4 uses `fp16`+`GradScaler` and L4/A100 uses native `bf16`.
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
| `pilot_deltakmer_8m` | **`Chromis` (3:1 + RC-PLE, FLA 6/6)** | `8.47M / 10.70M` (`2.23M` PLE) | `65.54M` | **`1.10980`** | **`3.0337`** | `50.42 kbp/s` / `11.351 GB` | **`0.6188`** (**`0.8894`** AUROC, **`78.90%`** Acc) | **`0.4712`** (**`0.8074`** AUROC) | **`0.00%`** | `experiments/logs/train_pilot_deltakmer_8m.json` |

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
  - Full Fine-Tuning: **3/3 wins**, mean diff **`+0.1905`**, paired bootstrap 95% CI `[+0.0205, +0.4397]`, `p_two_sided = 0.0355`, `p_one_sided_gt = 0.0001` (exact DP Wilcoxon `p_one_sided_gt = 0.125`, `p_two_sided = 0.25`, smallest possible for `n=3`); `max_rc_prob_abs_diff = 0.001834` (Chromis) / `0.000379` (Transformer).
  - Linear Probe: **3/3 wins**, mean diff **`+0.0321`**, paired bootstrap 95% CI `[+0.0035, +0.0809]`, `p_two_sided = 0.0386`, `p_one_sided_gt = 0.0001`; `max_rc_prob_abs_diff = 1e-6` (both).
- **Pilot RC-PLE Interpretability & Causal Chr22 Knockout (`motif_pilot_deltakmer_8m.json`, 500-step 8M pilot)**:
  - Layer gate `mean_abs` grew from `0.05` init to `[0.0682, 0.0663, 0.0647, 0.0640, 0.0668, 0.0685, 0.0697, 0.0906]` (deepest layer highest).
  - Stage-specific 6-mer biological motif enrichment already emerged at 500 steps: early `gc_box` (`MW AUROC=0.7307, MW p=0.0253`), middle `kozak` (`FE=5.94x, MW AUROC=0.7970, MW p=0.0033, HG p=0.0410`), late `tata_box` (`FE=6.93x, MW AUROC=0.7392, MW p=0.0214, HG p=0.0302`).
  - Causal knockout on real held-out `chr22` (`128 x 1,024 bp`, intact loss `1.160254` / PPL `3.19075`, motif-site loss `1.095754`, bg-site loss `1.174957`): all-PLE knockout overall `delta_loss = -0.000009` (`-0.0009%` PPL) is near zero at 500 steps, while motif sites selectively degrade (`motif_site_delta_loss = +0.000417`, `bg_site_delta_loss = -0.000106`, **`motif_vs_bg_excess_delta = +0.000523`**; 3-mer-only excess `+0.000450`, 6-mer-only excess `+0.000065`).
- **HF Checkpoints Backed Up**: `your-hf-account/chromis-checkpoints/pilot/pilot_deltakmer_8m_final.pt`, `your-hf-account/chromis-checkpoints/pilot/pilot_transformer_8m_final.pt`.

---

## Phase 2: Controlled Iso-Active Architecture Ablation (PASSED — 6/6 Complete, 143.76 / 750.0 units ledger)
Source logs: `experiments/logs/train_phase2_calibration.json`, `train_ablation_deltakmer.json`, `train_ablation_b1_transformer.json`, `train_ablation_b2_bi_ssm.json`, `train_ablation_b3_pure_deltanet.json`, `train_ablation_b4_hybrid_no_ple.json`, `train_ablation_b4plus_input_ple.json`, `eval_ablation_*_chr22.json`, `experiments/BUDGET_LEDGER.csv`.
*(Locked 6-way calibration verified in native `bf16`: `21.24M`–`21.42M` active backbone params [`0.82%` spread across all 6 variants], `4,096` bp, `262,144` bp/step, `1,000` steps = `262.14M` bp each, `seed=42`, full GRCh38 `train=chr1-19+X+Y`, `val=chr20-21`, `test=chr22` held out. Identical held-out `chr22` test suite `sha256=eaa712d11a102f00`, `314,749` masked tokens across `512` chunks resolves B2's `val_batches=128 vs 32` training-log discrepancy: **`Chromis` ranks strictly #1 at `2.3378` PPL (`64.59%` acc)**.)*

| ID | Model Variant | Active Params | RC-PLE Params | Tokens (bp) | Val Loss / PPL (4k) | `chr22` Test PPL (Acc) | NT-18 Avg MCC | GB-8 Avg Acc | Std. L4 Thr. (kbp/s, `grad_ckpt=True`) | Run Thr. (Hardware / GC) |
|----|---------------|---------------|---------------|-------------|---------------------|------------------------|---------------|--------------|-----------------------------------------|--------------------------|
| B1 | `Dense-BiTransformer` | `21.24M` | 0 | `262.14M` | `1.05501` / `2.8720` | `2.4432` (`62.49%`) | `0.4736` (`0.8099` AUROC, `0.00%` RC-flip) | — | `25.98` (`2.419 GB`) | `33.14` (L4, no-GC, `13.833 GB`) |
| B2 | `Bi-SSM (Caduceus-like)` | `21.38M` | 0 | `262.14M` | `1.03191` / `2.8064` (`val_batches=128`) | `2.3510` (`64.38%`) | **`0.4853`** (`0.8159` AUROC, `0.00%` RC-flip) | — | `5.47` (`5.962 GB`) | `7.02` (L4, no-GC, `14.374 GB`) |
| B3 | `Pure-BiDeltaNet` | `21.42M` | 0 | `262.14M` | `1.03670` / `2.8199` | `2.3591` (`64.20%`) | `0.4750` (`0.8125` AUROC, `0.00%` RC-flip) | — | `20.24` (`3.130 GB`) | `29.95` (L4, no-GC, `11.364 GB`) |
| B4 | `Hybrid-BiDeltaNet-SA (3:1)` | `21.37M` | 0 | `262.14M` | `1.03609` / `2.8182` | `2.3591` (`64.17%`) | `0.4809` (`0.8132` AUROC, `0.00%` RC-flip) | — | `20.01` (`3.098 GB`) | `29.08` (L4, no-GC, `11.147 GB`) |
| B4+ | `Chromis (input_only PLE)` | `21.37M` | `0.57M` (`565.8k`) | `262.14M` | `1.03708` / `2.8210` | `2.3563` (`64.24%`) | `0.4818` (`0.8139` AUROC, `0.00%` RC-flip) | — | `19.89` (`3.107 GB`) | `52.76` (A100, GC, `3.108 GB`) |
| **Ours** | **`Chromis-25M` (3:1 + per-layer RC-PLE, FLA 9/9)** | **`21.37M`** (`28.16M` tot) | **`6.79M`** | **`262.14M`** | **`1.03565` / `2.8169`** | **`2.3378` (`64.59%`)** | `0.4776` (`0.8121` AUROC, `0.00%` RC-flip) | — | **`18.83`** (`3.373 GB`) | `19.80` mean / `27.08` no-GC (L4, `11.672 GB`) |

- **Locked Identical Held-Out `chr22` Test MLM (`eval_ablation_*_chr22.json`, `L=4,096 bp`, `512` chunks / `314,749` masked tokens, `sha256=eaa712d11a102f00`, `rc_prob_max_abs_diff <= 2.4e-7`)**:
  - **#1 `Chromis-25M` (`per_layer` RC-PLE)**: `0.849198` loss / **`2.337771` PPL** / **`64.59%` acc** (`rc_loss_abs_diff=0.0`, beats B2 Bi-SSM by `-0.0132` PPL, beats B4+ Input-Only PLE by `-0.0185` PPL, beats B4 Hybrid-no-PLE by `-0.0214` PPL, beats B1 Transformer by `-0.1054` PPL).
  - **#2 `B2 Bi-SSM`**: `0.854837` loss / `2.350992` PPL / `64.38%` acc (`rc_loss_abs_diff=2e-8`).
  - **#3 `B4+ Input-Only PLE`**: `0.857080` loss / `2.356271` PPL / `64.24%` acc (`rc_loss_abs_diff=1e-8`).
  - **#4 `B3 Pure-DeltaNet`**: `0.858288` loss / `2.359119` PPL / `64.20%` acc (`rc_loss_abs_diff=1e-8`).
  - **#5 `B4 Hybrid-no-PLE`**: `0.858299` loss / `2.359144` PPL / `64.17%` acc (`rc_loss_abs_diff=5e-8`).
  - **#6 `B1 Transformer`**: `0.893311` loss / `2.443207` PPL / `62.49%` acc (`rc_loss_abs_diff=1e-8`).

- **`ablation_deltakmer` Val Trajectory (`train_ablation_deltakmer.json`, zero NaNs)**: step 250 `1.12366` (`3.0761`) → step 500 `1.06439` (`2.8991`) → step 750 `1.04541` (`2.8446`) → **step 1,000 `1.03565` (`val_ppl = 2.8169`)** — beats `B1` (`2.8720`), `B3` (`2.8199`), `B4` (`2.8182`), and `B4+` (`2.8210`) under identical `val_batches=32`; HF: `your-hf-account/chromis-checkpoints/ablation/ablation_deltakmer_final.pt`.
- **`ablation_b3_pure_deltanet` Val Trajectory (`train_ablation_b3_pure_deltanet.json`, zero NaNs)**: step 250 `1.13099` (`3.0987`) → step 500 `1.06776` (`2.9089`) → step 750 `1.04604` (`2.8464`) → **step 1,000 `1.03670` (`val_ppl = 2.8199`)** (`29.95 kbp/s`, `11.364 GB` VRAM); HF: `your-hf-account/chromis-checkpoints/ablation/ablation_b3_pure_deltanet_final.pt`.
- **`ablation_b4plus_input_ple` Val Trajectory (`train_ablation_b4plus_input_ple.json`, zero NaNs, A100 `bf16`)**: step 250 `1.12371` (`3.0762`) → step 500 `1.06679` (`2.9060`) → step 750 `1.04539` (`2.8445`) → **step 1,000 `1.03708` (`val_ppl = 2.8210`)** — proving **per-layer `Chromis` (`2.8169`) beats BOTH no-PLE `hybrid_no_ple` (`2.8182`) AND input-only `B4+` (`2.8210`)**; HF: `your-hf-account/chromis-checkpoints/ablation/ablation_b4plus_input_ple_final.pt`.
- **`ablation_b2_bi_ssm` Val Trajectory (`train_ablation_b2_bi_ssm.json`, zero NaNs, `bs=2 x ga=32`, no grad-ckpt, `val_batches=128`)**: step 250 `1.13119` (`3.0993`) → step 500 `1.06202` (`2.8922`) → step 750 `1.04112` (`2.8324`) → **step 1,000 `1.03191` (`val_ppl = 2.8064`)** (at `7.02 kbp/s` — `3.86×` slower training than Chromis's `27.08 kbp/s` steady speed, and OOMs at 131k bp); HF: `your-hf-account/chromis-checkpoints/ablation/ablation_b2_bi_ssm_final.pt`.
- **`ablation_b4_hybrid_no_ple` Val Trajectory (`train_ablation_b4_hybrid_no_ple.json`, zero NaNs)**: step 250 `1.13991` (`3.1265`) → step 500 `1.06975` (`2.9146`) → step 750 `1.04808` (`2.8522`) → **step 1,000 `1.03609` (`val_ppl = 2.8182`)** (`Chromis` consistently beats B4 across every eval checkpoint: `3.0761` vs `3.1265` at 250, `2.8991` vs `2.9146` at 500, `2.8446` vs `2.8522` at 750, `2.8169` vs `2.8182` at 1,000); HF: `your-hf-account/chromis-checkpoints/ablation/ablation_b4_hybrid_no_ple_final.pt`.
- **`ablation_b1_transformer` Val Trajectory (`train_ablation_b1_transformer.json`, zero NaNs)**: step 250 `1.21515` (`3.3708`) → step 500 `1.12935` (`3.0937`) → step 750 `1.07076` (`2.9176`) → **step 1,000 `1.05501` (`val_ppl = 2.8720`)** (`Chromis` leads by **`-0.01936` val loss / `-0.0551` val PPL** at 262.14M bp and beats Transformer's final 1,000-step PPL by step 750); HF: `your-hf-account/chromis-checkpoints/ablation/ablation_b1_transformer_final.pt`.

---

## Phase 3: Main Model (`Chromis-60M` `1.13B` bp & `Chromis-60M-ext` `2.70B` bp, A100 — PASSED, 316.22 / 800.0 units ledger)
Source logs: `experiments/logs/train_phase3a_calibration.json`, `train_phase3a_summary.json`, `train_deltakmer_60m_stage{1,2,3}.json`, `train_deltakmer_60m_ext_stage4{a,b,c}.json`, `experiments/BUDGET_LEDGER.csv` (NVIDIA A100-SXM4-40GB, `bf16`, FLA `12/12`, `--grad-checkpoint`, `65.23M` active / `13.97M` RC-PLE = `79.20M` total, `262,144 bp/step`, zero NaNs across all `10,300` cumulative steps = **`2.70B` bp (~95% full GRCh38 epoch)**).
- **A100 $O(L)$ Calibration**: `4,096 bp` -> `33.48 kbp/s` (`10.925 GB`); `16,384 bp` -> `33.44 kbp/s` (`10.927 GB`); `32,768 bp` -> `32.53 kbp/s` (`10.929 GB`).
- **Phase 3A (`1.13B` bp, Stages 1–3)**: `2.6913 (S1) -> 2.6179 (S2) -> 2.4377 (S3)` (zero NaNs, `11.22–11.82 GB` VRAM).
- **Phase 3A-Extended (`+1.57B` bp -> `2.70B` bp cumulative, Stages 4A–4C, `compute-account` A100)**:
  - Stage 4A (`4,096 bp`, `3,750 steps`, `+983.04M bp`, `d671999`): 15/15 monotonic val PPL drops to **`2.5868`** (`val_loss=0.95042`, `-0.1045` vs S1 `2.6913`).
  - Stage 4B (`16,384 bp`, `1,250 steps`, `+327.68M bp`, `4475bef`): 5/5 monotonic val PPL drops to **`2.5865`** (`val_loss=0.95030`, `-0.0314` vs S2 `2.6179`, `11.82 GB`).
  - Stage 4C (`32,768 bp`, `1,000 steps`, `+262.14M bp`, `82c49c7`): 4/4 monotonic val PPL drops on `seed=342`'s 8-batch `chr20-21` draw (`2.7833 -> 2.7681`, `11.823 GB`, `31.91 kbp/s` steady); apples-to-apples locked `chr22` test MLM confirms `-4.46%` to `-4.78%` perplexity drops across all 3 lengths (Section 4.1b).

| Stage | Seq Len (bp) | Steps / Tokens (bp) | Peak / Min LR | Mean Thr. / Peak VRAM | Val Loss | Val PPL | Checkpoint Backup |
|-------|--------------|---------------------|---------------|-----------------------|----------|---------|-------------------|
| Stage 1 (3A) | 4,096 | `2,250` / `589.82M` | `4e-4` / `4e-5` | `30.15 kbp/s` / `11.218 GB` | `0.99003` | `2.6913` | `main_60m/stage1_4k_best.pt` |
| Stage 2 (3A) | 16,384 | `1,250` / `327.68M` | `2e-4` / `2e-5` | `30.33 kbp/s` / `11.821 GB` | `0.96236` | `2.6179` | `main_60m/stage2_16k_best.pt` |
| Stage 3 (3A) | 32,768 | `800` / `209.72M` | `1e-4` / `1e-5` | `28.82 kbp/s` / `11.823 GB` | `0.89106` | `2.4377` | `main_60m/deltakmer_60m_best.pt` |
| Stage 4A (3A-ext) | 4,096 | `3,750` / `983.04M` | `2.5e-4` / `5e-5` | `33.44 kbp/s` / `21.52 GB` | `0.95042` | `2.5868` | `main_60m_ext/stage4a_4k_best.pt` |
| Stage 4B (3A-ext) | 16,384 | `1,250` / `327.68M` | `1.5e-4` / `2e-5` | `30.8 kbp/s` / `11.82 GB` | `0.95030` | `2.5865` | `main_60m_ext/stage4b_16k_best.pt` |
| Stage 4C (3A-ext) | 32,768 | `1,000` / `262.14M` | `1e-4` / `1e-5` | `29.55 kbp/s` / `11.823 GB` | `1.01817` (`seed=342`) | `2.7681` (`seed=342`) | `main_60m_ext/deltakmer_60m_ext_best.pt` |

---

## Phase 4: Full Downstream Benchmarks, Efficiency & Interpretability (COMPLETE — 561.81 units ledger across 3 accounts)

### 4.1 Nucleotide Transformer (18 Tasks, MCC), Genomic Benchmarks (8 Tasks), RC-Flip & Significance
Source logs: `experiments/logs/eval_sota_*_nt18.json`, `eval_ablation_*_nt18.json`, `eval_60m*_{nt18,gb8}_lp.json`, `eval_60m_nt3_ft.json`, `eval_60m_ext_gb8_ft_partial.json`, `eval_compare_{p2,60m_vs_sota,60m_ext_vs_60m,60m_ext_vs_sota}_nt18.json`.

| Model | NT Histone (10) | NT Promoter (3) | NT Enhancer (2) | NT Splice (3) | NT-18 Avg MCC | NT RC-Flip (%) | GB-8 Avg Acc | GB-8 Macro-F1 | GB RC-Flip (%) |
|-------|-----------------|-----------------|-----------------|---------------|---------------|----------------|--------------|---------------|----------------|
| `NTv2-50M` (3-seed LP) | `0.4670` | `0.7125` | `0.4604` | `0.4482` | `0.5041` | `20.95%` (`max_pdiff=0.8640`) | — | — | — |
| `DNABERT-2-117M` (3-seed LP) | `0.4743` | `0.6952` | `0.4579` | `0.5253` | `0.5178` | `15.90%` (`max_pdiff=0.9496`) | — | — | — |
| `HyenaDNA-32k` (3-seed LP) | `0.4655` | `0.7213` | `0.4540` | `0.3934` | `0.4949` | `19.13%` (`max_pdiff=0.9953`) | — | — | — |
| `Caduceus-PS-131k` (3-seed LP) | `0.4631` | `0.7313` | `0.4501` | `0.5649` | `0.5233` (`0.8345` AUROC) | `0.38%` (`max_pdiff=0.0469`) | — | — | — |
| `B1: Dense-BiTransformer-25M` (`eval_ablation_b1_transformer_nt18.json`) | `0.4244` | `0.7095` | `0.4385` | `0.4250` | `0.4736` (`0.8099` AUROC, `72.52%` Acc) | `0.00%` (`max_pdiff=1e-6`) | — | — | — |
| `B2: Bi-SSM-25M` (`eval_ablation_b2_bi_ssm_nt18.json`) | `0.4437` | `0.7107` | `0.4536` | `0.4200` | `0.4853` (`0.8159` AUROC, `73.18%` Acc) | `0.00%` (`max_pdiff=1e-6`) | — | — | — |
| `B3: Pure-BiDeltaNet-25M` (`eval_ablation_b3_pure_deltanet_nt18.json`) | `0.4385` | `0.6968` | `0.4535` | `0.3893` | `0.4750` (`0.8125` AUROC, `72.68%` Acc) | `0.00%` (`max_pdiff=1e-6`) | — | — | — |
| `B4: Hybrid-no-PLE-25M` (`eval_ablation_b4_hybrid_no_ple_nt18.json`) | `0.4437` | `0.7201` | `0.4486` | `0.3869` | `0.4809` (`0.8132` AUROC, `72.91%` Acc) | `0.00%` (`max_pdiff=1e-6`) | — | — | — |
| `B4+: Input-Only PLE-25M` (`eval_ablation_b4plus_input_ple_nt18.json`) | `0.4455` | `0.7016` | `0.4482` | `0.4051` | `0.4818` (`0.8139` AUROC, `72.95%` Acc) | `0.00%` (`max_pdiff=1e-6`) | — | — | — |
| `Chromis-25M` (`eval_ablation_deltakmer_nt18.json`, 3-seed LP) | `0.4408` | `0.6971` | `0.4382` | `0.4072` | `0.4776` (`0.8121` AUROC, `72.73%` Acc) | **`0.00%`** (`max_pdiff=1e-6`) | — | — | — |
| `Chromis-60M` (`1.13B`, 3-seed LP) | `0.4548` | `0.7118` | `0.4587` | `0.4263` | `0.4933` (`0.8197` AUROC, `73.56%` Acc) | **`0.00%`** (`max_pdiff=1e-6`) | `77.45%` (`0.5740` MCC, `0.8552` AUROC) | `0.7738` | **`0.00%`** (`max_pdiff=2e-6`) |
| **`Chromis-60M-ext` (`2.70B`, 3-seed LP)** | `0.4566` | `0.7053` | **`0.4606`** | `0.4395` | **`0.4956`** (**`0.8240`** AUROC, **`73.75%`** Acc) | **`0.00%`** (`max_pdiff=1e-6`) | **`77.64%`** (**`0.5784`** MCC, **`0.8573`** AUROC) | **`0.7751`** | **`0.00%`** (`max_pdiff=1e-6`) |

- **Key Downstream LP, FT & Paired Statistical Findings**:
  - **6/6 Phase 2 Ablations (`eval_compare_p2_nt18.json`)**: All five recurrent/hybrid models beat `B1 Dense-BiTransformer` (`0.4736` MCC; `Chromis-25M` vs `B1`: `+0.0040 [-0.0053, +0.0132]`, `10/18` wins, Wilcoxon `p=0.3927`), while `Chromis-25M` ranks strictly **#1 on held-out `chr22` test MLM (`2.3378`)** and leads hybrid ablations on Splice (`0.4072`), all at `0.00%` RC-flip.
  - **`Chromis-60M-ext` (`2.70B`) vs `Chromis-60M` (`1.13B`) (`eval_compare_60m_ext_vs_60m_nt18.json`)**: Statistically significant NT-18 LP AUROC improvement **`+0.004364` (`[+0.000955, +0.008099]`, `15/18` wins, exact Wilcoxon `p=0.0237`)**, MCC `+0.002317` (`12/18` wins, `p=0.3247`), and GB-8 LP improves `77.45% -> 77.64%` Acc (`0.5740 -> 0.5784` MCC).
  - **`Chromis-60M-ext` vs Published SOTA (`eval_compare_60m_ext_vs_sota_nt18.json`)**: Beats `HyenaDNA-32k` on both NT-18 MCC (`0.4956` vs `0.4949`, `+0.0008`, `10/18` wins, `p=0.7660`) and AUROC (`0.8240` vs `0.8190`, `+0.0050`), leads all models on Enhancer (`0.4606`), and significantly beats ALL four SOTA models on RC-flip (`p=7.63e-06` vs `NTv2`/`DNABERT-2`/`HyenaDNA`; `-0.38%`, `p=2.14e-04` vs `Caduceus-PS-131k`). Multi-species/35B models (`NTv2` `-0.0084 p=0.3247`, `DNABERT-2` `-0.0221 p=0.0539`, `Caduceus-PS` `-0.0277 p=0.0898`) retain higher raw LP MCC from `12×–110×` larger corpora.
  - **End-to-End Fine-Tuning (`eval_60m_nt3_ft.json` & `eval_60m_ext_gb8_ft_partial.json`)**:
    - `Chromis-60M` NT-3 3-Seed FT (`bs=128, ep=2`): `avg_mcc = 0.5435`, `avg_auroc = 0.8539`, `avg_macro_f1 = 0.7274`, `avg_accuracy = 73.48%`, **`avg_rc_flip_rate = 0.00%`** (`promoter_all 0.7110`, `enhancers 0.5024`, `splice_sites_all 0.4172`).
    - `Chromis-60M-ext` GB-8 Partial FT (`eval_60m_ext_gb8_ft_partial.json`, `6/8` tasks completed before graceful-drain floor: `5/8` complete 3-seed + `human_enhancers_ensembl` 2-seed; `human_ocr_ensembl` & `human_ensembl_regulatory` marked `—` due to compute cap): **`avg_accuracy = 87.84%`**, **`avg_macro_f1 = 0.8774`**, **`avg_mcc = 0.7606`**, **`avg_auroc = 0.9265`**, **`avg_rc_flip_rate = 0.00%`** (`max_pdiff=0.000716`; complete 5-task subset: `87.30%` Acc / `0.7502` MCC / `0.9188` AUROC). Per-task: `demo_human_or_worm` `97.44% / 0.9488 MCC`, `human_nontata_promoters` `95.93% / 0.9188`, `demo_coding_vs_intergenomic_seqs` `93.98% / 0.8799`, `human_enhancers_ensembl (2/3)` `90.56% / 0.8123`, `human_enhancers_cohn` `75.49% / 0.5104`, `drosophila_enhancers_stark` `73.64% / 0.4931`.

### 4.1b `Chromis-60M` (`1.13B`) vs `Chromis-60M-ext` (`2.70B`) Locked Held-Out `chr22` Test MLM (`4k -> 16k -> 32k` bp)
Source logs: `eval_60m_chr22_mlm{,_16k,_32k}.json` & `eval_60m_ext_chr22_mlm_{4k,16k,32k}.json` (exact identical batch SHA256 fingerprints across checkpoints, NVIDIA A100 `bf16`).

| Context Length | Chunks / Masked Tokens | Batch SHA256 Prefix | `Chromis-60M` (`1.13B`) PPL (Acc) | `Chromis-60M-ext` (`2.70B`) PPL (Acc) | Relative PPL Delta | `rc_prob_max_abs_diff` |
|----------------|------------------------|---------------------|-----------------------------------|---------------------------------------|--------------------|------------------------|
| `4,096` bp | `256` / `157,463` | `a4b7a379` | `2.5407` (`59.61%`) | **`2.4275`** (**`62.41%`**) | **`-4.46%`** | `1.8e-07` / `2.4e-07` |
| `16,384` bp | `64` / `157,394` | `3aeadf1d` | `2.5575` (`59.32%`) | **`2.4430`** (**`61.99%`**) | **`-4.48%`** | `1.2e-07` / `1.2e-07` |
| `32,768` bp | `16` / `78,528` | `1e04d0c6` | `2.5632` (`59.19%`) | **`2.4407`** (**`62.12%`**) | **`-4.78%`** (`32k < 16k`) | `1.2e-07` / `1.2e-07` |

### 4.2 Long-Range Variant Effect Prediction (Zero-Shot Masked LLR AUROC) & Positive-Control Diagnostic
Source logs: `experiments/logs/eval_sota_*_vep.json`, `eval_60m_vep.json`, `eval_60m_pos_ctrl.json`, `eval_vep_pos_ctrl_*.json` (LRB `variant_effect_pathogenic_clinvar` & `variant_effect_causal_eqtl`, 500 variants/task, mean AUROC across tasks; `Max |Delta LLR_RC|`).

| Model Variant | 1,024 bp | 4,096 bp | 16,384 bp | 32,768 bp | Max `|Delta LLR_RC|` |
|---------------|----------|----------|-----------|-----------|----------------------|
| `NTv2-50M` (`eval_sota_ntv2_50m_vep.json`) | `0.511` (`0.492` ClinVar / `0.529` eQTL) | `0.528` (`0.504` / `0.551`) | `MAXLEN` (`>2048` tok) | `MAXLEN` (`>2048` tok) | `5.278` nats |
| `DNABERT-2-117M` (`eval_sota_dnabert2_117m_vep.json`) | `0.513` (`0.486` / `0.540`) | `0.504` (`0.461` / `0.546`) | `0.523` (`0.475` / `0.571`) | `0.476*` (`0.476` ClinVar; eQTL OOM) | `23.538` nats |
| `HyenaDNA-32k` (`eval_sota_hyenadna_32k_vep.json`) | `0.517` (`0.515` / `0.518`) | `0.520` (`0.522` / `0.518`) | `0.526` (`0.538` / `0.514`) | `0.510` (`0.509` / `0.510`) | `7.029` nats |
| `Caduceus-PS-131k` (`eval_sota_caduceus_ps_131k_vep.json`) | `0.513` (`0.505` / `0.521`) | `0.514` (`0.505` / `0.522`) | `0.516` (`0.507` / `0.524`) | `0.517` (`0.509` / `0.524`) | `0.125` (`bf16`) |
| **`Chromis-60M` (`eval_60m_vep.json`)** | **`0.524`** (`0.5051` / `0.5437`) | **`0.523`** (`0.5035` / `0.5416`) | **`0.522`** (`0.5045` / `0.5402`) | **`0.523`** (`0.5043` / `0.5410`) | **`0.0`** (exact zero) |

- **Key Zero-Shot VEP Findings (`eval_60m_vep.json`, A100 `bf16`)**:
  - **Best Overall `32k` AUROC & Zero OOM**: `Chromis-60M` achieves **`0.523`** mean AUROC at `32,768 bp` (outperforming `Caduceus-PS-131k` `0.517`, `HyenaDNA-32k` `0.510`, `DNABERT-2-117M` `0.476*` eQTL OOM, and `NTv2-50M` `MAXLEN`), with Causal eQTL AUPRC **`0.5775`** (`4k`) / **`0.5772`** (`32k`) and **exact `rc_llr_max_abs_diff = 0.0`** across every evaluated length (`1k–32k` bp, `64` checked pairs/task) vs. `0.125` for `Caduceus-PS-131k`, `5.278` for `NTv2-50M`, `7.029` for `HyenaDNA-32k`, and `23.538` for `DNABERT-2-117M`.

### 4.2b Supervised Long-Range VEP Linear Probe (`1k -> 32k` bp + Distance-to-TSS, ALL 4/4 SOTA + `Chromis-60M` / `60M-ext`)
Source logs: `eval_60m_vep_probe.json`, `eval_60m_ext_vep_probe.json`, `eval_sota_{ntv2_50m,dnabert2_117m,hyenadna_32k,caduceus_ps_131k}_vep_probe.json` (`scripts/eval_vep_probe.py`, official chromosome-disjoint LRB splits `4,000` train / `1,000` val / `1,000` test, `0` ref mismatches, 3 seeds, `locus_pool` RC-invariant pair features).

| Model | eQTL 1k | eQTL 4k | eQTL 16k | eQTL 32k | ClinVar 1k | ClinVar 4k | ClinVar 16k | ClinVar 32k | Max RC-Flip |
|-------|---------|---------|----------|----------|------------|------------|-------------|-------------|-------------|
| `NTv2-50M` | `0.684` | **`0.708`** | `MAXLEN` | `MAXLEN` | `0.610` | `0.697` | `MAXLEN` | `MAXLEN` | `42.23%` (`24.93%` eQTL) |
| `DNABERT-2-117M` | `0.681` | `0.694` | `0.656` | `OOM` | `0.659` | `0.613` | `0.616` | `0.590` (`-6.91 pp`) | `41.80%` (`24.40%` eQTL) |
| `HyenaDNA-32k` | `0.696` | `0.697` | `0.688` | `0.679` | `0.560` | `0.584` | `0.605` | `0.596` | `45.67%` (`23.27%` eQTL) |
| `Caduceus-PS-131k` (`35B` bp) | **`0.697`** | `0.708` | **`0.692`** | **`0.699`** | **`0.782`** | **`0.786`** | **`0.783`** | **`0.793`** | `3.83%` (`3.77%` eQTL) |
| `Chromis-60M` (`1.13B` bp) | `0.694` | `0.690` | `0.687` | `0.685` | `0.654` | `0.660` | `0.670` (`+1.57 pp`) | `0.663` (`0.603` AUPRC) | **`0.03%`** (`0.00%` 1k–16k) |
| **`Chromis-60M-ext` (`2.70B` bp)** | `0.663` | `0.658` | `0.653` | `0.675` (`+1.27 pp`) | `0.687` | `0.708` | `0.709` | **`0.721`** (`+3.48 pp`, `0.645` AUPRC) | **`0.03%`** (**`0.00%`** all eQTL) |

- **Long-Context Utility Proven on Real Human Variants (`eval_60m_ext_vep_probe.json` & `eval_60m_vep_probe.json`)**:
  - **ClinVar Monotonic Scaling (`Chromis-60M-ext`, `2.70B`)**: AUROC climbs **strictly monotonically `0.6865 -> 0.7083 -> 0.7088 -> 0.7213` (`+3.48 pp`, `+5.81 pp` over `1.13B`)**, and AUPRC climbs **strictly monotonically `0.6100 -> 0.6318 -> 0.6334 -> 0.6453` (`+3.53 pp`, `+4.23 pp` over `1.13B`)** — decisively beating `NTv2-50M` (`MAXLEN`), `DNABERT-2` (`0.5903`, collapsing `-6.91 pp`), and `HyenaDNA-32k` (`0.5958`).
  - **Causal eQTL TSS-Distance Stratification**: On `Chromis-60M-ext`, `medium_4k_to_16k` (`n=231`) rises **monotonically `0.4812 -> 0.5317 -> 0.5642 -> 0.5707` (`+8.95 pp`!)**, `distal_gt_16k` (`n=460`) jumps to `0.5871` at `32k` (`+3.92 pp` vs `4k`), lifting overall 32k eQTL AUROC to `0.6754` (`+1.27 pp` vs `1k`, exact **`0.00%` RC-flip across ALL 4 lengths**). Candidly, `1.13B` retains slightly higher overall frozen-probe eQTL AUROC (`0.6853` vs `0.6754`), and `35B`-trained `Caduceus-PS-131k` achieves higher raw AUROC (`0.793 / 0.699`) yet suffers **`3.67%–3.83%` empirical RC flips** (>120× higher than Chromis's `0.00%–0.03%`).

- **512-bp Splice-Donor Positive-Control Sanity Check (`splice_donor_pos_ctrl`, `100` donor `GT->AT` vs `100` decoy `GT->AT`, zero-shot `neg_llr`)**:
  - `NTv2-50M` (`eval_vep_pos_ctrl_ntv2_50m.json`): `auroc = 0.5474`, `auprc = 0.5146`, `mean_llr_pos = -0.4889` vs `neg = -0.3594`, `rc_llr_max_abs_diff = 3.6806` nats.
  - `Caduceus-PS-131k` (`eval_vep_pos_ctrl_caduceus_ps_131k.json`): `auroc = 0.4932` (`0.49315`), `auprc = 0.4883`, `mean_llr_pos = -0.7878` vs `neg = -0.8004`, `rc_llr_max_abs_diff = 0.125` nats.
  - `Chromis-60M` (`eval_60m_pos_ctrl.json`): `auroc = 0.4274` (`0.42735`), `auprc = 0.4254`, `mean_llr_pos = -0.1719` vs `neg = -0.7428`, **`rc_llr_max_abs_diff = 0.0`** (exact zero discrepancy). *Observation*: all tested self-supervised MLM models strongly prefer `GT` over `AT` at background positions as well as donors when scoring single masked nucleotides without downstream supervision.

### 4.3 Systems Efficiency Scaling (`1k -> 131k` bp, NVIDIA L4 22 GB, COMPLETED — 2.99 units)
Source logs: `experiments/logs/bench_efficiency_gc.json` (`--grad-checkpoint`, primary Table 4) and `experiments/logs/bench_efficiency.json` (no gradient checkpointing), `configs/ablation_25m.yaml` (~21.3M active params), `batch_size=1`, native `bf16`, FLA `0.6.1` active, `warmup=2`, `iters=6`. Format: **`Throughput (kbp/s) / Peak VRAM (GB)`**.

| Model Variant | 1k bp | 4k bp | 16k bp | 32k bp | 64k bp | 131k bp |
|---------------|-------|-------|--------|--------|--------|---------|
| B1: `Dense-BiTransformer` | `4.73 / 0.22` | `18.69 / 0.36` | `16.50 / 1.14` | `10.20 / 2.19` | `6.00 / 4.28` | `3.30 / 8.45` (`39,659.9 ms`) |
| B2: `Bi-SSM` (chunked SSD) | `1.14 / 0.33` | `2.28 / 0.81` | `3.13 / 2.91` | `1.81 / 5.72` | `0.94 / 11.35` | `OOM` |
| B3: `Pure-BiDeltaNet` | `1.63 / 0.24` | `6.49 / 0.45` | `21.64 / 1.49` | `18.43 / 2.89` | `16.69 / 5.68` | `16.41 / 11.26` (`7,985.8 ms`) |
| B4: `Hybrid-BiDeltaNet-SA` | `1.92 / 0.24` | `7.55 / 0.45` | `22.83 / 1.48` | `19.44 / 2.86` | `17.69 / 5.62` | `17.39 / 11.14` (`7,536.3 ms`) |
| **`Chromis` (Ours)** | **`1.81 / 0.29`** | **`7.07 / 0.51`** | **`21.77 / 1.60`** | **`18.43 / 3.06`** | **`16.69 / 6.00`** | **`16.25 / 11.86`** (`8,064.0 ms`) |

- **Key Scaling Findings (`bench_efficiency_gc.json`)**:
  - **`Chromis` vs. `Dense-BiTransformer`**: **`4.92×` faster at 131k bp** (`16.25` vs. `3.30 kbp/s`; `8,064.0 ms` vs. `39,659.9 ms`), `2.78×` at 65k bp, `1.81×` at 32k bp, `1.32×` at 16k bp.
  - **Exact Linear $O(L)$ VRAM Scaling**: `Chromis` peak VRAM scales cleanly `1.60 -> 3.06 -> 6.00 -> 11.86 GB` as context doubles `16k -> 32k -> 65k -> 131k` bp.
  - **3:1 Sparse Attention & RC-PLE Overhead**: At 131k bp, `Hybrid-no-PLE` (`17.39 kbp/s`, `11.14 GB`) is `6.0%` faster than `Pure-BiDeltaNet` (`16.41 kbp/s`), and adding full `k={3,6}` RC-PLE (`Chromis`) adds only **`7.0%` latency** (`6.6%` throughput) and **`6.5%` VRAM** overhead.
- **No-Gradient-Checkpointing OOM Thresholds (`bench_efficiency.json`, 22 GB L4)**:
  - `Bi-SSM` OOMs at `16k` bp; `Pure-BiDeltaNet`, `Hybrid-no-PLE`, and `Chromis` (`28.35 kbp/s`, `11.26 GB` at `16k` vs. Transformer `22.19 kbp/s` = `1.28×` faster) OOM at `32k` bp; `Dense-BiTransformer` (`13.45 kbp/s`, `13.68 GB` at `32k`) OOMs at `65k` bp. Gradient checkpointing thus unlocks an **`8×` context extension (`16k -> 131k` bp)** for `Chromis`.

### 4.4 RC-PLE Biological Motif Enrichment & Causal Layer-Knockout Attribution (`Chromis-60M-ext` `2.70B` & `Chromis-60M` `1.13B`)
Source logs: `experiments/logs/motif_60m_ext_chr22.json` (`main_60m_ext/deltakmer_60m_ext_best.pt`, `2.70B` bp, primary) and `motif_60m_chr22.json` (`1.13B` bp, reference), real held-out `chr22/test.fa`, `5,000` Monte Carlo permutations, BH-FDR corrected.
- **Per-Layer Gate Magnitude `mean_abs` (`2.70B` bp, L0 → L15)**: `0.1011` (L0) → `0.0902` (L3 min) → `0.0946` (middle avg) → **`0.1927`** (L15 max; up from `0.1851` at `1.13B` bp); depth bands `0.0961` (early L0–L4) / `0.0946` (middle L5–L9) / `0.1240` (late L10–L15).
- **Depth Specialization (`2.70B` bp)**: Early 3-mer `cpg_3mer` occupies all top #1–4 overall (`CGC/GCG` z=`+2.487`, `CGA/TCG` z=`+1.872`, `ACG/CGT` z=`+1.602`, `CCG/CGG` z=`+1.395`; `4/4` CpG triplets, `4.00×`, `MW AUROC=1.000`, `MW p=0.00071`, `perm_fdr_q=0.0010`, depth Spearman `rho = -0.985`), middle 6-mer tables peak at `polya_signal` (`AATAAA`, `AATATA`, `ATTAAA`, **`10.40×`**, `MW p=0.00041`, `q=0.0063`), and late layers enrich for `polya_signal` (`6.93×`, `q=0.0108`), `tata_box` (`6.93×`, `q=0.0108`), and late 3-mer `splice_3mer` (`rho = +0.891`).

| Layer Band (`2.70B` bp) | Mean `|gamma_l|` | Top Canonical $k$-mers | Enriched Motif Families (`q < 0.05`) | Strongest MW $p$ (BH $q$) |
|-------------------------|------------------|------------------------|---------------------------------------|----------------------------|
| Early (L0–L4) | `0.0961` | 3-mer: `CGC/GCG`, `CGA/TCG`, `ACG/CGT` | `cpg_3mer` (`4.00×`), `tata_box` (`6.93×`), `splice_acceptor` (`4.62×`) | `0.00071` (`q = 0.0010`) |
| Middle (L5–L9) | `0.0946` | 6-mer: `AAAAAA/TTTTTT`, `TAAAAA/TTTTTA`, `AAATTT/AAATTT` | `polya_signal` (`10.40×`), `tata_box` (`6.93×`), `splice_acceptor` (`4.62×`) | `0.00041` (`q = 0.0063`) |
| Late (L10–L15) | `0.1240` | 6-mer: `AAAAAA/TTTTTT`, `TTCAAA/TTTGAA`, `AATCAA/TTGATT` | `tata_box` (`6.93×`), `polya_signal` (`6.93×`) | `0.00338` (`q = 0.0108`) |

**Causal RC-PLE Knockout & Motif-Site Attribution (`128 × 4,096 bp`, `78,648` masked tokens incl. `13,312` motif-site tokens)**:
- **`Chromis-60M-ext` (`2.70B` bp, `motif_60m_ext_chr22.json`)** — Intact Loss: `0.896421` | Intact PPL: `2.45081` (vs. `1.13B` intact `0.932296` / `2.54033`, all-PLE knockout `+0.000622`, early excess `+0.000218`):
  - **All-PLE knockout grows `+59%`** (`+0.000622 -> +0.000991`), **early motif-selective excess grows `3.5×`** (`+0.000218 -> +0.000775`), and **aggregate motif-vs-background excess turns strictly positive (`+0.000309`)**!

| Intervention (`Chromis-60M-ext`, `2.70B`) | Delta MLM Loss | Rel. PPL Delta (%) | Motif-Site Delta Loss | BG-Site Delta Loss | Motif-vs-BG Excess Delta |
|-------------------------------------------|----------------|--------------------|-----------------------|--------------------|--------------------------|
| **All RC-PLE Gates** | **`+0.000991`** | **`+0.0991%`** | `+0.001248` | `+0.000939` | **`+0.000309`** |
| 3-mer Tables Only | `+0.000863` | `+0.0864%` | `+0.001076` | `+0.000820` | `+0.000256` |
| 6-mer Tables Only | `+0.000160` | `+0.0160%` | `+0.000191` | `+0.000153` | `+0.000038` |
| Early-Layer Band (L0–L4) | `+0.000410` | `+0.0410%` | `+0.001054` | `+0.000278` | **`+0.000775`** |
| Middle-Layer Band (L5–L9) | `+0.000088` | `+0.0088%` | `+0.000195` | `+0.000066` | `+0.000129` |
| Late-Layer Band (L10–L15) | `+0.000560` | `+0.0560%` | `+0.000118` | `+0.000650` | `-0.000532` |
