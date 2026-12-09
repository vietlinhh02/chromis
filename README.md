# DeltaKmer: Bidirectional Hybrid Gated DeltaNet with Sparse Attention and RC-Equivariant Per-Layer $k$-mer Embeddings for Long-Range Genomics

[![Status](https://img.shields.io/badge/status-active%20research-blue)]()
[![Budget](https://img.shields.io/badge/compute%20budget-2500%20Colab%20units-green)]()

> **Cold-Start Handoff & Autonomous Execution Playbook:** See [`HANDOFF_MASTER_GUIDE.md`](HANDOFF_MASTER_GUIDE.md) for the complete architectural invariants, live experimental snapshot, hard-won Colab/FLA gotchas, verified CLI commands for Phases 0–5, and ready-to-paste AI resume prompt.

**DeltaKmer** adapts the core architectural innovations of Qwen 4 — **3:1 Hybrid Gated DeltaNet + Sparse Attention** and **Per-Layer N-gram Embeddings (PLE)** — into a **bidirectional, reverse-complement (RC) equivariant DNA foundation model** trained from scratch.

## Key Scientific Ideas
1. **Bidirectional Hybrid Gated DeltaNet + Block-Sparse Attention (`Bi-HDN-SA`)**:
   - Alternates 3 Bidirectional Gated DeltaNet layers ($O(L)$ linear complexity with delta-rule associative memory updates) with 1 Block-Sparse Global Attention layer to directly capture ultra-long enhancer–promoter interactions without $O(L^2)$ memory explosion.
2. **Reverse-Complement Equivariant Per-Layer $k$-mer Embeddings (`RC-PLE`)**:
   - Adapts Qwen 4's Per-Layer N-gram Embeddings to DNA's 4-base alphabet (`A, C, G, T`), forming exact, zero-collision multi-scale $k$-mer lookup tables ($k \in \{3, 6\}$: codons and regulatory hexamers) injected with learned per-layer gates while preserving exact RC equivariance.
   - Enables direct **biological motif interpretability** by inspecting learned high-norm/high-gate 6-mer entries per layer.
3. **Controlled Compute-Matched Evaluation**:
   - Fair comparison at matched parameters and pretraining tokens against Dense Bidirectional Transformer, Bidirectional SSM (Caduceus-style), Pure Bi-Gated DeltaNet, and Hybrid Bi-Gated DeltaNet + Sparse Attention (w/o PLE), plus published SOTA checkpoints (HyenaDNA, Caduceus, DNABERT-2, Nucleotide Transformer v2).

## Repository Layout
- `RESEARCH_PLAN.md`: Full research proposal, math formulation, benchmarks, and 6-phase compute budget.
- `AGENTS.md`: Autonomous 24/7 operating manual for `/goal` and `/swarm` agents (including strict Colab unit guardrails and Git sync rules).
- `GOAL_PROMPT.md`: Ready-to-use prompts to launch `/goal` and `/swarm`.
- `src/deltakmer/`: Core model, RC-PLE module, tokenizer, and data streaming pipeline.
- `configs/`: YAML configs for smoke tests, controlled ablations, and main long-context pretraining.
- `scripts/`: Pretraining, downstream evaluation, efficiency benchmarking, motif interpretability, and Colab budget tracking.
- `experiments/`: Compute ledger (`BUDGET_LEDGER.csv`) and live results log (`RESULTS.md`).
- `paper/`: Manuscript outline (`OUTLINE.md`), LaTeX draft, and figures.

## Quick Local Verification
```bash
python3 -m unittest discover -s tests -p "test_*pure*.py" -v
python3 scripts/colab_budget.py summary
```
