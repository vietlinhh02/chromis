# Research Plan: DeltaKmer

**Working Title**: *DeltaKmer: Bidirectional Hybrid Gated DeltaNet with Sparse Attention and Reverse-Complement Per-Layer $k$-mer Embeddings for Long-Range Genomic Modeling*

**Target Venues**: ICML / NeurIPS / ICLR (Main Track or AI4Science / MLGenX Workshop), *Bioinformatics*, or *Nature Machine Intelligence*.

---

## 1. Problem Statement & Motivation

Long-range DNA sequence modeling faces a fundamental three-way trade-off:
1. **Quadratic Transformers** (Nucleotide Transformer, DNABERT-2) capture global enhancer–promoter dependencies accurately, but scale as $O(L^2)$ and struggle beyond a few kilobases.
2. **Pure Linear / State-Space Models** (HyenaDNA, Caduceus / MambaDNA) scale linearly to 100k+ bp, but compress the entire context into a fixed-size decaying state, hurting exact motif recall and distant point-to-point retrieval.
3. **Single-Nucleotide Tokenization vs. $k$-mer / BPE Tokenization**: Single-nucleotide resolution is essential for single-nucleotide variant (SNV) effect prediction and exact reverse-complement (RC) symmetry, yet wastes early network capacity reconstructing local codon/hexamer motifs (`TATAAA`, `AATAAA`, `GTAAGT`, CpG islands).

**Key Insight (Adapting Qwen 4 to Genomics)**:
Qwen 4 demonstrated two breakthroughs for long-context language modeling: (a) a **3:1 Hybrid Gated DeltaNet + Sparse Attention** backbone combining delta-rule linear recurrence with periodic sparse global lookup, and (b) **Per-Layer N-gram Embeddings (PLE)** decoupling static associative knowledge from active sequence compute.

DNA is an *ideal* scientific testbed where these principles become cleaner and stronger than in natural language:
- Unlike natural language's huge vocabulary (where N-gram tables require lossy hashing and tens of billions of parameters), DNA has only **4 canonical bases (`A, C, G, T`)**. Exact $3$-mer ($4^3 = 64$) and $6$-mer ($4^6 = 4096$) lookup tables have **zero hash collisions**, tiny memory cost, and direct biological semantics (codons & core transcription factor binding motifs).
- Unlike causal text generation, DNA is **double-stranded, bidirectional, and reverse-complement (RC) symmetric**, requiring a principled architectural redesign rather than a naive port.

---

## 2. Core Technical Contributions

### Contribution 1: Bidirectional Hybrid Gated DeltaNet + Block-Sparse Attention (`Bi-HDN-SA`)
- **Macro-block (4 layers)**: 3 layers of **Bidirectional Gated DeltaNet** followed by 1 layer of **Block-Sparse Global Attention**.
- **Bidirectional Gated DeltaNet**: Processes the sequence forward ($h^{\rightarrow}$) and backward ($h^{\leftarrow}$) with shared or RC-coupled Gated DeltaNet blocks using Triton chunkwise kernels (`flash-linear-attention`), combining outputs via a learned gated fusion.
- **Why DeltaNet > Mamba for DNA**: The delta rule actively erases/overwrites stale associations before writing new key-value pairs ($S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$), providing sharper associative retrieval of distant motifs.
- **Block-Sparse Attention (every 4th layer)**: Divides the sequence into blocks of size $B$ (e.g., $B=64$ bp), uses a lightweight learned block-summary indexer to attend to local window blocks + top-$K$ salient distant blocks, achieving $O(L \cdot K \cdot B)$ complexity with exact global point-to-point access.

### Contribution 2: Reverse-Complement Equivariant Per-Layer $k$-mer Embeddings (`RC-PLE`)
- At single-nucleotide resolution, for each position $i \in \{0, \dots, L-1\}$, compute exact $k$-mer indices centered/aligned at $i$ for $k \in \{3, 6\}$ (masked positions and boundaries map to a dedicated `UNK/MASK` index to prevent any MLM target leakage!).
- **CRITICAL ANTI-LEAKAGE RULE**: During Masked Language Modeling (MLM), any $k$-mer window overlapping a `[MASK]` position MUST be masked (`kmer_id = 0`) so the PLE table NEVER leaks masked nucleotides!
- **Exact RC Equivariance**: Represent hidden states with paired strand channels $H = [H^{(+)}, H^{(-)}] \in \mathbb{R}^{L \times 2d}$ (following Caduceus-PS). Given reverse-complement input $\overline{x}$:
  - The $k$-mer at position $i$ of $\overline{x}$ is the exact reverse-complement $\overline{m}$ of the $k$-mer at position $L-1-i$ of $x$ (when using centered/symmetric $k$-mer extraction or paired left/right offsets).
  - By feeding $E_{\ell}(m)$ into the $(+)$ channel and $E_{\ell}(\overline{m})$ into the $(-)$ channel with shared per-layer residual gate $\gamma_\ell$ (initialized near $0$ for stable training), the entire network remains **mathematically RC-equivariant**:
    $$f(\text{RC}(x)) = \text{RC}(f(x))$$
  - Downstream classification heads pool symmetrically over both strands, yielding **exact RC invariance** without test-time augmentation overhead.

### Contribution 3: Biological Interpretability & Controlled Scaling Analysis
- Inspect learned per-layer $k$-mer embedding norms $\|E_\ell(m)\|_2$ and layer gates $\gamma_\ell$ across network depth to test whether shallow layers specialize in low-level composition (CpG, codons) while deeper layers weight regulatory motifs (TATA box, splice donors/acceptors, poly-A signals).
- Quantify scaling behavior (perplexity, downstream MCC, VRAM, and kbp/s throughput from 1k to 64k+ bp).

---

## 3. Experimental Design & Benchmarks

### 3.1 Pretraining Corpora (100% Open & Reproducible)
- **Primary Corpus**: Human Reference Genome **GRCh38** (~3.1B bp, standard train/val/test chromosome split following HyenaDNA & Caduceus: e.g., chr14 & chr15 held out for validation/test, or standard HG38 split).
- **Optional Multi-Species Expansion (if Phase 3 budget allows)**: Ensembl multi-species mammalian/vertebrate subset (~10B–15B bp) to boost cross-species generalization.
- **Objective**: Masked Language Modeling (15% random masking + span masking option to prevent trivial single-base interpolation, with strict k-mer overlap masking).

### 3.2 Controlled Compute-Matched Ablation Suite (Phase 2 — Core Scientific Table)
All 5 models trained from scratch with **identical parameter budget (~25M–30M active params)**, **identical GRCh38 data order**, **identical token budget (~3B–5B bp)**, and **identical optimizer/LR schedule**:

| ID | Model Variant | Sequence Mixer | Sparse Global Attn | RC-PLE ($k \in \{3,6\}$) | RC Equivariant |
|----|---------------|----------------|--------------------|--------------------------|----------------|
| B1 | `Dense-BiTransformer` | Full Self-Attention (RoPE) | N/A | No | Post-hoc / Equiv |
| B2 | `Bi-SSM (Caduceus-like)` | Bi-Mamba2 / Bi-SSM | No | No | Yes |
| B3 | `Pure-BiDeltaNet` | Bi-Gated DeltaNet (all layers) | No | No | Yes |
| B4 | `Hybrid-BiDeltaNet-SA` | 3× Bi-DeltaNet + 1× Sparse Attn | Yes (1:3) | No | Yes |
| **Ours** | **`DeltaKmer`** | **3× Bi-DeltaNet + 1× Sparse Attn** | **Yes (1:3)** | **Yes ($k=3,6$)** | **Yes** |

Plus targeted micro-ablations (Phase 2b / Reserve):
- PLE $k$-mer scale: $k=3$ only vs. $k=6$ only vs. $k \in \{3,6\}$.
- Hybrid ratio: 1:1 vs. 3:1 vs. 7:1.
- Masking hygiene check: confirm zero data leakage in RC-PLE.

### 3.3 Downstream Evaluation Suites (Phase 4)
1. **Nucleotide Transformer Benchmark (18 tasks)** (`InstaDeepAI/nucleotide_transformer_downstream_tasks_revised`):
   - Histone marks (10), Promoters (3), Enhancers (2), Splice sites (3). Metric: **MCC**.
2. **Genomic Benchmarks (8 tasks)** (`katarinagresova/Genomic_Benchmarks`):
   - Regulatory/enhancer/promoter/coding classification. Metric: **Top-1 Accuracy & Macro-F1**.
3. **Long-Range Genomics / Variant Effect Prediction (VEP)**:
   - Long-context eQTL / enhancer–promoter / chromatin accessibility tasks (8k–32k bp context) where quadratic Transformers degrade or OOM.
4. **Systems Efficiency Scaling**:
   - Throughput (kbp/s) and Peak VRAM (GB) on A100 across sequence lengths: `1k, 4k, 8k, 16k, 32k, 64k, 131k` bp.
5. **External SOTA Baselines** (reported + reproduced on same eval harness):
   - HyenaDNA (tiny/medium), Caduceus-Ph & Caduceus-PS, DNABERT-2, Nucleotide Transformer v2 (50M / 100M / 500M).

---

## 4. Compute Budget Plan (Hard Cap: 2,500 Google Colab Units)

*Reference burn rates (conservative estimates; actuals logged in `experiments/BUDGET_LEDGER.csv`):*
- **T4**: ~2 units/hr | **L4**: ~5 units/hr | **A100**: ~13 units/hr

| Phase | Goal | Target GPU | Max Hours | Unit Cap | Exit Gate (Must Pass Before Next Phase) |
|-------|------|------------|-----------|----------|-----------------------------------------|
| **Phase 0** | Colab env setup, `fla` Triton verification, GRCh38 data download/cache, 5M smoke test | T4 / L4 | ~6 h | **30** | All torch tests pass, exact RC-equivariance error `< 1e-4`, loss drops cleanly over 200 steps |
| **Phase 1** | 8M pilot comparison (`DeltaKmer` vs `BiTransformer`), end-to-end NT eval harness validation | L4 | ~25 h | **150** | Pilot val perplexity & 3-task NT MCC logged; checkpoint save/resume verified |
| **Phase 2** | Controlled 25M–30M 5-way ablation (`B1–B4` + `DeltaKmer`, ~3B–4B bp each, 4k bp ctx) | A100 | ~55 h | **750** | Full ablation table completed; verify `DeltaKmer` beats `B1/B2/B3/B4` on val PPL & subset NT tasks |
| **Phase 3** | Main `DeltaKmer-60M` progressive long-context pretraining (4k → 16k → 32k bp, ~12B–15B bp) | A100 | ~60 h | **800** | Converged 60M checkpoint pushed to HF Hub / backed up; strong long-range val PPL |
| **Phase 4** | Full downstream benchmarks (18 NT + 8 Genomic Benchmarks + Long-Range VEP + VRAM/Speed + Motif Analysis) | L4 / A100 | ~45 h | **450** | All benchmark tables & figures generated in `experiments/RESULTS.md` and `paper/figures/` |
| **Phase 5** | Paper drafting, LaTeX tables, figure polishing, reproducibility audit | Local CPU | — | **0** | Complete compilable `paper/main.tex` + clean public-ready repo |
| **Reserve** | Extra ablations (PLE $k$-mer size, hybrid ratio, error recovery) | L4 / A100 | ~25 h | **320** | Only used if needed for stronger paper evidence |
| **TOTAL** | | | | **2,500** | |

---

## 5. Risk Register & Mitigations

| Risk | Mitigation |
|------|------------|
| **RC-PLE MLM target leakage** (k-mer window peeks at masked base) | Strictly zero-out any $k$-mer index whose window overlaps ANY `[MASK]` token; add automated unit test (`test_no_mlm_leakage`) that fails if changing a masked base changes any non-masked k-mer ID. |
| **Colab VM timeout / disconnect** (sessions can recycle after ~12–24h) | Checkpoint every 500–1000 steps to persistent storage (Hugging Face Hub private repo or downloaded locally / Drive) and always resume seamlessly via `--resume`. |
| **Idle VM burning units** | Prefer `colab run` (auto-teardown) for batch jobs; always run `colab stop -s <name>` immediately after interactive/persistent runs; check `colab sessions` at start and end of every work cycle. |
| **`fla` Triton version mismatch on Colab** | Pin & verify `flash-linear-attention` in Phase 0; maintain a pure-PyTorch chunked fallback in `blocks.py` for CPU debugging and unit tests. |
| **Sparse Attention block indexer instability from scratch** | Warm up Sparse Attention layers with dense local+strided masking or smooth temperature annealing on top-$K$ block selection during the first 10% of steps. |
