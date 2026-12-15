# Chromis

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25229630.svg)](https://doi.org/10.5281/zenodo.25229630)

Chromis is a bidirectional DNA sequence model for studying long-range context in the
human reference genome. It processes one base per token and uses a paired-strand
architecture to preserve reverse-complement (RC) symmetry.

[Preprint (Zenodo DOI)](https://doi.org/10.5281/zenodo.25229630) ·
[Manuscript](paper/Chromis-paper.pdf) · [Research poster](paper/poster.html) · [Figure preview](paper/preview.html) ·
[Results and protocols](experiments/RESULTS.md) · [Run artifacts](experiments/logs) ·
[Compute & Funding Proposal](docs/COMPUTE_PROPOSAL.md)

![Chromis architecture diagram showing paired DNA strands and a hybrid sequence mixer](paper/figures/fig1_architecture.png)

The model interleaves three bidirectional Gated DeltaNet layers with one block-sparse
attention layer. Learned 3-mer and 6-mer tables add local sequence features at each
layer. The masked language modeling head is RC-equivariant and the sequence
classification head is RC-invariant under the mathematical construction described in
the manuscript. The Python package and CLI variant retain the identifier `deltakmer`.

## Run Chromis locally

You need Python 3.13, [Git](https://git-scm.com/) and
[uv](https://docs.astral.sh/uv/). Clone with a GitHub account that has access
to the private repository.

### 1. Clone and run the CPU checks

```bash
git clone https://github.com/vietlinhh02/chromis.git
cd chromis
uv venv --python 3.13
uv pip install -e .
.venv/bin/python -m unittest discover -s tests -p 'test_*pure*.py' -v
```

These tests check tokenization, reverse-complement behavior, masking, and model
configs. They run without PyTorch or genomic data.

### 2. Train a small model on synthetic data

```bash
uv pip install --index-url https://download.pytorch.org/whl/cpu torch
uv pip install numpy
OMP_NUM_THREADS=2 .venv/bin/python scripts/train_pretrain.py \
  --config configs/tiny_smoke.yaml --synthetic --no-fla \
  --seq-len 128 --batch-size 1 --grad-accum-steps 1 \
  --max-steps 5 --log-every 1 --val-batches 2 --run-name local_smoke \
  --out-dir checkpoints/local_smoke --log-json checkpoints/local_smoke/metrics.json
```

The trainer prints loss for steps 1–5 and runs validation at the end. Look for
`metrics.json`, `latest.pt`, and `best.pt` under `checkpoints/local_smoke/`.
The smoke test uses newly initialized weights and puts its outputs in a directory
ignored by Git.

### 3. Prepare GRCh38 for research runs

In a separate GPU environment with CUDA-compatible PyTorch, install the optional
dependencies with `uv pip install -e '.[gpu]'`. Check that
`torch.cuda.is_available()` returns `True`. Prepare the human reference data:

```bash
.venv/bin/python scripts/prepare_grch38.py --out-dir data/processed/grch38 --no-fasta
.venv/bin/python scripts/train_pretrain.py --help
```

The preparation script downloads chromosome files and writes a manifest and
binary sequence files under `data/processed/grch38/`. Use that path with the
trainer's `--data-dir` and one of the [experiment configs](configs).
The [experiment report](experiments/RESULTS.md) describes the split, model,
and training budget for each comparison. Original checkpoints require
separate access. For checkpoint transfers, pass your authorized Hub repository
with `--hf-repo` for training and evaluation, or `--repo`
for `scripts/hf_sync.py`.

## Reported results

| Evaluation | Result | Scope |
| --- | --- | --- |
| Held-out chr22 MLM ablation | **2.3378 perplexity** | Lowest among six active-parameter-matched variants at 4,096 bp |
| Continued pretraining | **2.5632 → 2.4407 perplexity** | 1.13B → 2.70B processed bases on identical 32,768-bp test batches |
| NT-18 frozen probes | **0.8240 AUROC**, 0.4956 MCC | Extended checkpoint, three probe seeds. Checkpoint comparison AUROC 0.8197 → 0.8240 with nominal paired Wilcoxon p = 0.0237 |
| GB-8 frozen probes | **77.64% accuracy** | Extended checkpoint, all eight tasks, three seeds |
| Partial GB-8 fine-tuning | **87.84% accuracy**, 0.9265 AUROC | Six evaluated tasks. Five use three seeds and one uses two |
| Reverse-complement consistency | **0.00% observed label flips** | Extended checkpoint on NT-18 and GB-8 frozen probes |
| 131,072-bp GPU benchmark | **16.25 vs. 3.30 kbp/s** | Chromis vs. dense attention on NVIDIA L4 with gradient checkpointing. Peak GPU memory was 11.86 vs. 8.45 GB |

The ablation ranking above is for masked prediction. The bidirectional SSM scored
higher on NT-18 MCC in the same ablation. The long-context GPU benchmark uses the
approximately 21M-active ablation family. The 60M-family models were pretrained at
contexts up to 32,768 bp. Processed bases count sampled windows with multiplicity.

## Reproduce the study

- **Data.** [The GRCh38 preparation script](scripts/prepare_grch38.py) creates split
  manifests and memory-mapped sequence files. Training uses chr1–19, X, and Y.
  Validation uses chr20–21 and the locked MLM test uses chr22. The split holds out
  coordinates by chromosome. Related sequences can still occur across chromosomes.
- **Pretraining.** [Configs](configs) define the pilot, controlled ablation, and
  60M-family runs. The main checkpoints have 65.23M active backbone parameters and
  79.20M total. Use the trainer's `--help` for sequence-length and resume arguments.
  The report lists each stage and its corresponding run.
- **Downstream evaluation.** [Classification and zero-shot VEP](scripts/eval_downstream.py)
  and [supervised VEP](scripts/eval_vep_probe.py) cover distinct protocols. Check the
  run log for the split, checkpoint, seed coverage, and missing results before comparing.
- **Systems.** [The efficiency harness](scripts/bench_efficiency.py) records throughput,
  peak GPU memory and out-of-memory results with and without checkpointing.
- **Artifacts.** Rebuild table macros with `python scripts/make_figures.py --tables`
  in the evaluation environment. The [manuscript source](paper/main.tex) uses the
  generated macros, [figures](paper/figures), and [bibliography](paper/references.bib).
  The figures and [A0 poster](paper/poster.html) share an editable
  [research template](paper/research-template.css). Install Google Sans for matching
  renders. To rebuild PNG and PDF exports, run `python scripts/make_figures.py` in an environment with Playwright
  and Chromium. Use `--html-only` to regenerate the figure sources without a browser.
  Checkpoint weights and raw GRCh38 files are outside this repository.

## Compute collaboration

Under an audited self-funded budget of **1,043.20 Google Colab units (~$100)**, we pretrained
the 60M-family checkpoints (`Chromis-60M-ext`, 65.23M active / 79.20M total parameters,
2.70B processed bases) and achieved **0.00% observed RC-flip** on NT-18 and GB-8 frozen
probes. We are seeking GPU credits, cluster time, micro-grants, or a research collaboration
to scale Chromis to **100M–300M active parameters**, **35B+ processed bases across
multi-species genomes**, and **131 kbp native context**, starting from the
[approximately 100M-active parameter configuration](configs/flagship_100m_long.yaml).

The proposed study will compare the scaled model against published baselines at matched
training exposure, complete the outstanding GB-8 fine-tuning runs, release all open weights
on Hugging Face, and submit the full study to a peer-reviewed venue.
See the [compute & funding proposal](docs/COMPUTE_PROPOSAL.md) for verified results,
milestones, and budget estimates.

For compute or research collaboration, contact the
[repository maintainer](https://github.com/vietlinhh02) (`2022606767@st.haui.edu.vn`).

## Repository layout

| Path | Contents |
| --- | --- |
| [`src/deltakmer/`](src/deltakmer) | Tokenizer, model, sequence mixers, and RC embeddings |
| [`configs/`](configs) | Model and training configurations |
| [`scripts/`](scripts) | Data preparation, training, evaluation, figures, and compute ledger tooling |
| [`tests/`](tests) | CPU and PyTorch model checks |
| [`experiments/`](experiments) | Results, JSON artifacts, and compute ledger |
| [`paper/`](paper) | Manuscript and figures |
| [`docs/archive/`](docs/archive) | Original research plan |

## Citation

If you refer to this project, please cite the Zenodo preprint:

```bibtex
@misc{nguyen2026chromis,
  title  = {Chromis: Bidirectional Hybrid Gated DeltaNet with Block-Sparse Attention and Reverse-Complement Per-Layer k-mer Embeddings for Long-Range Genomic Modeling},
  author = {Nguyen, Viet Linh},
  year   = {2026},
  doi    = {10.5281/zenodo.25229630},
  url    = {https://doi.org/10.5281/zenodo.25229630}
}
```
