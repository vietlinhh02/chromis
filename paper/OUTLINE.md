# Paper Manuscript Outline — DeltaKmer

**Title**: *DeltaKmer: Bidirectional Hybrid Gated DeltaNet with Sparse Attention and Reverse-Complement Per-Layer $k$-mer Embeddings for Long-Range Genomic Modeling*

## Structure (8–9 pages main text + Appendix, NeurIPS/ICML/ICLR style)

1. **Abstract (~200 words)**
   - Problem: Long-range DNA modeling suffers from quadratic attention bottlenecks vs. fixed-state SSM forgetting, and single-base tokenization wastes early capacity on local motifs.
   - Method: DeltaKmer adapts Qwen 4's hybrid linear-sparse architecture and per-layer N-gram embeddings into a bidirectional, exact reverse-complement (RC) equivariant genomic foundation model.
   - Results: Compute-matched gains across ablations, strong Nucleotide Transformer (18 tasks) & Genomic Benchmarks (8 tasks), linear memory scaling to 64k–131k bp, and spontaneous recovery of canonical biological motifs in RC-PLE tables.

2. **Introduction**
   - Figure 1 (Hero): Architecture overview comparing (a) Quadratic Transformer, (b) Pure SSM (Caduceus), and (c) DeltaKmer (3× Bi-Gated DeltaNet + 1× Block-Sparse Attn + RC-PLE).
   - Core thesis: DNA's 4-letter alphabet makes exact, collision-free per-layer $k$-mer embeddings uniquely synergistic with hybrid delta-rule linear recurrence.

3. **Related Work**
   - DNA Foundation Models (DNABERT-2, Nucleotide Transformer v2, HyenaDNA, Caduceus, Evo/Evo-2).
   - Hybrid Linear-Sparse Architectures & Per-Layer Embeddings (Gated DeltaNet, Mamba-2, Qwen3.5/Qwen4 Hybrid DeltaNet + QSA + PLE).
   - Reverse-Complement Equivariance in Genomics.

4. **Method: The DeltaKmer Architecture**
   - 4.1 Single-Nucleotide & Leak-Free Multi-Scale $k$-mer Indexing ($k \in \{3, 6\}$).
   - 4.2 Exact Reverse-Complement Equivariant Per-Layer $k$-mer Embeddings (`RC-PLE`) with formal equivariance proof (Proposition 1).
   - 4.3 Bidirectional Gated DeltaNet Layer (`Bi-GDN`) & Delta-Rule State Updates.
   - 4.4 Periodic Block-Sparse Global Attention (`Bi-BSA`, 3:1 macro-block ratio).
   - 4.5 Pretraining Objective (Leak-free MLM + progressive context extension).

5. **Experiments**
   - 5.1 Experimental Setup (GRCh38 split, matched compute budget, hyperparameters).
   - 5.2 Controlled Architecture Ablation (Table 1: B1–B4 vs. DeltaKmer).
   - 5.3 Downstream Regulatory Genomics (Table 2: NT 18-task suite; Table 3: Genomic Benchmarks 8-task suite).
   - 5.4 Long-Range Genomics & Variant Effect Prediction (Figure 2: accuracy vs. context length).
   - 5.5 Systems Efficiency Scaling (Figure 3: Throughput kbp/s & Peak VRAM vs. length 1k → 131k bp).

6. **Biological Interpretability of RC-PLE**
   - Figure 4: Layer-wise gate magnitudes $\gamma_\ell$ and top-weighted 6-mers per layer vs. canonical biological motifs (TATA box, poly-A, splice donor/acceptor, CpG).
   - Ablation on $k$-mer scales ($k=3$, $k=6$, $k \in \{3,6\}$) and hybrid layer ratio.

7. **Discussion, Limitations & Future Work**
   - Multi-species scaling, extension to protein/RNA/multi-omics, sparse indexer optimization.

8. **Reproducibility & Ethics Statement**
   - Full open-source code, checkpoints, exact compute budget disclosure (within 2,500 Colab units).
