# Chromis

Chromis is a bidirectional DNA sequence model for studying long-range context in the
human reference genome. It processes one base per token and uses a paired-strand
architecture to preserve reverse-complement (RC) symmetry.

[Manuscript](paper/main.pdf) · [Research poster](paper/poster.html) · [Figure preview](paper/preview.html) ·
[Results and protocols](experiments/RESULTS.md) · [Run artifacts](experiments/logs) ·
[Compute collaboration](#compute-collaboration)

![Chromis architecture diagram showing paired DNA strands and a hybrid sequence mixer](paper/figures/fig1_architecture.png)

The model interleaves three bidirectional Gated DeltaNet layers with one block-sparse
attention layer. Learned 3-mer and 6-mer tables add local sequence features at each
layer. The masked language modeling head is RC-equivariant and the sequence
classification head is RC-invariant under the mathematical construction described in
the manuscript. The Python package and CLI variant retain the identifier `deltakmer`.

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

## Quick start

Python 3.10+ is supported. From the repository root, install the base package and run
the CPU checks for tokenization, RC k-mer indexing, masking, and configurations.

```bash
uv venv
uv pip install -e .
.venv/bin/python -m unittest discover -s tests -p 'test_*pure*.py' -v
```

For model execution, use an environment with a CUDA-compatible PyTorch installation
and the repository's GPU extras. Run the trainer with synthetic inputs to check the
pipeline before allocating a longer run.

```bash
uv pip install -e '.[gpu]'
.venv/bin/python scripts/train_pretrain.py --config configs/tiny_smoke.yaml \
  --synthetic --seq-len 128 --batch-size 1 --grad-accum-steps 1 \
  --max-steps 5 --log-every 1 --run-name local_smoke
```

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
  The figures and [poster](paper/poster.html) use editable HTML/CSS. To rebuild PNG
  and PDF exports, run `python scripts/make_figures.py` in an environment with Playwright
  and Chromium. Use `--html-only` to regenerate the figure sources without a browser.
  Checkpoint weights and raw GRCh38 files are outside this repository.

## Compute collaboration

We are seeking GPU credits, cluster time, or a research collaboration to evaluate
the [approximately 100M-active parameter configuration](configs/flagship_100m_long.yaml)
on human reference DNA. A short hardware calibration will establish memory use,
throughput, and the cost of a staged training run.

The proposed study will compare the larger model with the 60M-family checkpoints at
matched training exposure where feasible, complete the outstanding GB-8 fine-tuning
runs, and publish configurations, run logs, and both positive and negative results.
GPU-hour targets can be scoped with the provider after calibration.
See the [compute partnership proposal](docs/COMPUTE_PROPOSAL.md) for milestones and deliverables.

For compute or research collaboration, contact the
[repository maintainer](https://github.com/vietlinhh02).

## Repository layout

| Path | Contents |
| --- | --- |
| [`src/deltakmer/`](src/deltakmer) | Tokenizer, model, sequence mixers, and RC embeddings |
| [`configs/`](configs) | Model and training configurations |
| [`scripts/`](scripts) | Data preparation, training, evaluation, figures, and compute ledger tooling |
| [`tests/`](tests) | CPU and PyTorch model checks |
| [`experiments/`](experiments) | Results, JSON artifacts, and compute ledger |
| [`paper/`](paper) | Manuscript and figures |
| [`docs/archive/`](docs/archive) | Historical plans and experiment handoff notes |

If you refer to this project, cite the manuscript title and link to the Git commit or
release you used.
