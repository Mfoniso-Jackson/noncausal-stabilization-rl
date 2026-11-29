# Symbolic Stabilization: Does Interference Generalize to a Neural Agent?

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_neural_architecture.md before any of the data below was collected. N=1 rerun fresh in this script for full internal comparability. Holm-Bonferroni correction applied across the 2-test primary family; the N=1 own-effect is reported uncorrected, as a continuity check against the already-published neural_raw result.

## Results

| test | group A mean | group B mean | t | raw p | holm p | Cohen's d | significant |
|---|---:|---:|---:|---:|---:|---:|---|
| N1_own_effect (uncorrected continuity check) | 0.0265 | 0.0085 | 4.293 | 0.0002 | n/a | 1.623 | n/a |
| N2_own_effect | 0.0053 | 0.0055 | -0.155 | 0.8779 | 0.8779 | -0.059 | False |
| interference_N2_vs_N1 | 0.0053 | 0.0265 | 5.309 | 0.0000 | 0.0000 | 2.007 | True |

## Verdict
N=1 (fresh rerun) mean: 0.0265 (published neural_raw v=0.95: 0.0265).
N=2 own effect (corrected): False.
Interference (N2 < N1, corrected): True.
