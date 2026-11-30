# Symbolic Stabilization: Does an Explicit Per-Symbol Representation Change Interference?

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_attention_architecture.md before any of the data below was collected. N=1 rerun fresh in this script. Holm-Bonferroni correction applied across the 3-test primary family; the N=1 own-effect is reported uncorrected, as a baseline sanity check (no prior published value exists for this new architecture).

## Results

| test | group A mean | group B mean | t | raw p | holm p | Cohen's d | significant |
|---|---:|---:|---:|---:|---:|---:|---|
| N1_own_effect (uncorrected baseline check, no prior published value for this architecture) | 0.0205 | 0.0090 | 2.749 | 0.0104 | n/a | 1.039 | n/a |
| N2_own_effect | 0.0753 | 0.0723 | 0.910 | 0.3706 | 0.3706 | 0.344 | False |
| interference_N2_vs_N1 | 0.0753 | 0.0205 | -12.802 | 0.0000 | 0.0000 | -4.839 | True |
| S10_attention_N2_vs_neural_raw_N2 | 0.0753 | 0.0053 | 31.525 | 0.0000 | 0.0000 | 11.915 | True |

## Verdict
N=1 (fresh rerun) mean: 0.0205 (new architecture, no prior published value).
N=2 own effect (corrected): False.
Interference (N2 < N1, corrected): True.
S10 supported (attention N2 significantly LARGER than neural_raw N2, corrected): True.
