# Compute partnership proposal for Chromis

Chromis Research Team seeks GPU credits, cluster access, or an in-kind research
collaboration to evaluate a larger DNA sequence model on the human reference genome.
The proposed model has approximately 100 million active backbone parameters.
The core question is whether extra capacity improves held-out masked prediction
and downstream benchmarks at comparable training exposure.

## Evidence from the current study

Chromis achieved a held-out chr22 perplexity of 2.3378 in a six-variant comparison
with matched active parameter counts and training exposure. Continuing pretraining
for the 60M-family model from 1.13 to 2.70 billion processed bases reduced perplexity
from 2.5632 to 2.4407 on matched 32,768-bp test batches. The extended checkpoint
reached 0.8240 AUROC on NT-18 frozen linear probes. End-to-end GB-8 fine-tuning
covered five tasks with three seeds and one with two seeds. These figures describe
the completed study and provide baselines for the proposed work.

[Manuscript](../paper/Chromis-paper.pdf) · [Poster](../paper/poster.pdf) ·
[Experiment report](../experiments/RESULTS.md)

## Proposed work

| Milestone | Work | Evidence to share |
| --- | --- | --- |
| Hardware calibration | Run the proposed configuration at short context, test checkpoint recovery, and measure steady-state throughput and peak memory. Check representative batches at longer planned context lengths. | GPU type and count, precision, batch size, memory, throughput, and a costed schedule. |
| Controlled scaling run | Train the larger model on GRCh38 using the existing chromosome split. Compare against the 60M family on fixed held-out batches at a matched processed-base budget where feasible. | Training curves, run configurations, checkpoints subject to storage and release arrangements, and locked evaluation results. |
| Downstream evaluation | Evaluate the larger model on NT-18 and GB-8 frozen probes. Complete the missing GB-8 fine-tuning runs for the existing extended checkpoint and document seed coverage before comparing fine-tuning results. | Per-task metrics, seed-level results, uncertainty, reverse-complement consistency and a clear record of incomplete or negative results. |

The [proposed configuration](../configs/flagship_100m_long.yaml) is the starting
point for calibration. Estimate GPU-hours separately for each stage from its
processed-base budget and measured throughput, then add validation, restart and
evaluation time. A provider can support the calibration milestone first and agree
on a training allocation after reviewing those measurements.

The team will publish the configurations, run logs, evaluation code, and a results
summary in the project repository. Contact the [repository maintainer](https://github.com/vietlinhh02)
to discuss hardware, access arrangements, and collaboration.
