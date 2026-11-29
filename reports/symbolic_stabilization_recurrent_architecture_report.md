# Symbolic Stabilization: Does Interference Generalize to a Recurrent Agent?

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_recurrent_architecture.md before any of the data below was collected. N=1 rerun fresh in this script for full internal comparability. Holm-Bonferroni correction applied across the 2-test primary family; the N=1 own-effect is reported uncorrected, as a continuity check against the already-published recurrent_gru result.

## Results

| test | group A mean | group B mean | t | raw p | holm p | Cohen's d | significant |
|---|---:|---:|---:|---:|---:|---:|---|
| N1_own_effect (uncorrected continuity check) | 0.0548 | 0.0229 | 5.376 | 0.0000 | n/a | 2.032 | n/a |
| N2_own_effect | 0.0111 | 0.0056 | 3.235 | 0.0031 | 0.0031 | 1.223 | True |
| interference_N2_vs_N1 | 0.0111 | 0.0548 | 12.462 | 0.0000 | 0.0000 | 4.710 | True |

## Verdict
N=1 (fresh rerun) mean: 0.0548 (published recurrent_gru v=0.95: ~d=2.03 effect).
N=2 own effect (corrected): True.
Interference (N2 < N1, corrected): True.
