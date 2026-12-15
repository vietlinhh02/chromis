# Funding & Compute Proposal: Scaling Chromis for Long-Range Genomic Modeling

**Applicant:** Viet Linh Nguyen (Undergraduate Researcher, Hanoi University of Industry)  
**Email:** `2022606767@st.haui.edu.vn`  
**Preprint (Zenodo DOI):** [https://doi.org/10.5281/zenodo.25229630](https://doi.org/10.5281/zenodo.25229630)  
**Open-Source Repository & Logs:** [https://github.com/vietlinhh02/chromis](https://github.com/vietlinhh02/chromis)  
**Audited Prior Compute:** 1,043.20 / 2,500.00 Google Colab units (~$100 USD)  
**Requested Support:** 2,000–4,000 A100-80GB GPU hours (or $3,000–$10,000 in compute/micro-grant funding)

---

## 1. Executive Summary

With only **1,043.20 audited Google Colab units (~$100)**, we designed, proved, implemented, and benchmarked **Chromis**—a single-nucleotide DNA foundation model combining bidirectional **Gated DeltaNet** (3 layers), periodic **RoPE Block-Sparse Global Attention** (1 layer), and leak-free **Reverse-Complement Per-Layer $k$-mer Embeddings (RC-PLE)** for $k \in \{3, 6\}$. Our `Chromis-60M-ext` checkpoint (65.23M active / 79.20M total parameters, 2.70B processed bases on GRCh38) achieves **0.00% observed reverse-complement (RC) label flips** on NT-18 and GB-8 frozen probes.

Currently, our 60M-family pretraining is limited to 2.70B bp of human-only GRCh38—**13× fewer tokens** than 35B-trained `Caduceus-PS-131k`—solely due to self-funded compute exhaustion. With a targeted compute or micro-grant allocation, we will scale Chromis to **150M–300M active parameters**, **35B+ processed bases across multi-species genomes**, and **131 kbp native context**, release all open weights on Hugging Face, and submit the full study to a peer-reviewed venue (**ICML / NeurIPS / ICLR / *Bioinformatics***).

---

## 2. Problem & Architectural Solution

Long-range gene regulation spans tens to hundreds of kilobases while double-stranded DNA encodes identical biological information on forward and reverse-complement strands. Existing DNA foundation models face three bottlenecks:

1. **Quadratic attention cost** restricts dense Transformers or forces coarse $k$-mer/BPE tokenization that breaks single-nucleotide variant (SNV) alignment.
2. **Strand inconsistency:** Non-RC baselines (`NTv2-50M`, `DNABERT-2-117M`, `HyenaDNA-32k`) flip **15.90%–20.95%** of NT-18 frozen-probe predictions under reverse complementation (and **41.80%–45.67%** on long-context variant probes).
3. **Pure SSM scaling & recall limits:** Pure decaying state-space models hit memory bottlenecks at very long contexts (Bi-SSM hits CUDA OOM at 131 kbp on a 22 GB L4 even with gradient checkpointing) and lack explicit point-to-point global retrieval.

Chromis resolves these via a 3:1 paired-strand hybrid macro-block with mathematically proven exact RC equivariance (MLM) and exact RC invariance (classification), zero MLM target leakage in RC-PLE, and linear-dominant activation memory.

---

## 3. Verified Evidence from the Completed Study

All numbers below are auto-populated from verified JSON logs in [`experiments/logs/`](../experiments/logs) and documented in the [preprint](https://doi.org/10.5281/zenodo.25229630) ([manuscript PDF](../paper/Chromis-paper.pdf) · [experiment report](../experiments/RESULTS.md)):

| Benchmark / Evaluation | Verified Result | Scope & Comparison |
| --- | --- | --- |
| **Controlled 6-way ablation (`chr22` MLM)** | **2.3378 perplexity (#1)** | Lowest among 6 iso-active variants (21.24M–21.42M active params, 4,096 bp, identical splits) |
| **Continued pretraining (`chr22` MLM)** | **2.5632 → 2.4407 PPL** | 1.13B → 2.70B processed bases on identical 32,768-bp test batches (−4.46% to −4.78% across 4k/16k/32k) |
| **NT-18 frozen linear probes (3 seeds)** | **0.8240 AUROC**, 0.496 MCC | `Chromis-60M-ext` (0.8197 → 0.8240 AUROC, nominal paired Wilcoxon $p = 0.0237$) |
| **GB-8 frozen linear probes (3 seeds)** | **77.64% Top-1 Acc** | `Chromis-60M-ext` across all 8 tasks (0.775 Macro-F1, 0.8573 AUROC) |
| **GB-8 end-to-end fine-tuning (partial)** | **87.84% Top-1 Acc** | `Chromis-60M-ext` across 6/8 evaluated tasks (5 with 3 seeds, 1 with 2 seeds; 0.9265 AUROC) |
| **Empirical RC consistency** | **0.00% label flips** | NT-18 & GB-8 frozen probes (vs. 0.38% `Caduceus-PS-131k`, 15.90%–20.95% non-RC SOTA); ≤0.03% on 1k–32k VEP |
| **Long-context ClinVar VEP probe** | **0.687 → 0.721 AUROC** | Monotonic scaling across 1k → 4k → 16k → 32k bp (`Chromis-60M-ext`, chromosome-disjoint 3-seed probe) |
| **Systems scaling (131,072 bp, L4 22 GB)** | **16.25 vs. 3.30 kbp/s** | **4.92× faster** than dense attention with gradient checkpointing (11.86 vs. 8.45 GB VRAM; Bi-SSM OOMs) |
| **Causal RC-PLE interpretability** | **+0.000775 excess loss** | Early-layer motif-vs-background knockout delta on `chr22`; depth-resolved CpG, TATA box & PolyA enrichment |

---

## 4. Proposed Work & Milestones (3–4 Months)

Starting from the [`configs/flagship_100m_long.yaml`](../configs/flagship_100m_long.yaml) configuration (~100M active parameters), we propose a staged, verifiable execution plan:

| Milestone | Scope & Technical Work | Deliverables & Evidence to Share |
| --- | --- | --- |
| **1. Hardware Calibration (Week 1–2)** | Profile 100M–300M active configs at 4k–131k bp on target GPUs (A100/H100), verify checkpoint recovery, and lock steady-state throughput/VRAM. | Hardware telemetry report, exact GPU-hour schedule, and costed training budget. |
| **2. Parity-Scale Multi-Species Pretraining (Weeks 3–10)** | Pretrain 150M–300M active Chromis on GRCh38 + multi-species mammalian genomes for **35B+ processed bases** across progressive context stages up to **131 kbp**. | Training curves, locked configs, intermediate & final checkpoints, and matched-exposure comparisons against 60M-family and SOTA baselines. |
| **3. Full Downstream Evaluation & Open Release (Weeks 11–16)** | Complete all NT-18 and GB-8 fine-tuning runs (including the 2 omitted GB-8 tasks), multi-seed pretraining ablations, and long-range VEP/regulatory benchmarks. | Open weights on Hugging Face (MIT / CC-BY 4.0), reproducible JSON logs, and manuscript submission to ICML / NeurIPS / ICLR or *Bioinformatics*. |

---

## 5. Indicative Budget & Open-Science Commitment

- **Compute (~85–100% of grant):** 2,000–4,000 A100-80GB GPU hours (approx. **$3,000–$8,500** depending on cloud/spot rates, or equivalent GCP / Modal / Hugging Face / NVIDIA Academic credits) covering calibration, 35B+ bp multi-stage pretraining up to 131 kbp, and multi-seed fine-tuning.
- **Data & Archiving (~0–15%):** Multi-species reference genome preprocessing and public checkpoint hosting.
- **Open-Science Commitment:** All code, training recipes, evaluation harnesses, negative results, and model weights will be released publicly under open licenses with full attribution to the compute/funding sponsor.

**Contact:** Viet Linh Nguyen · `2022606767@st.haui.edu.vn` · [github.com/vietlinhh02](https://github.com/vietlinhh02)
