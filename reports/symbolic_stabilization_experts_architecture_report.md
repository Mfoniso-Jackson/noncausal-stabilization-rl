# Symbolic Stabilization: Explicit Per-Symbol Representation, Take 2 (Independent Experts)

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_experts_architecture.md before any of the data below was collected. The N=2 naive-baseline sanity check is a first-class, pre-registered criterion this time (checked first), given what the attention architecture's diagnostic found.

## Results

| test | group A mean | group B mean | t | raw p | holm p | Cohen's d | significant |
|---|---:|---:|---:|---:|---:|---:|---|
| N2_naive_baseline_sanity_check (uncorrected, checked first) | 0.0033 | 0.0055 | -1.831 | 0.0777 | n/a | -0.692 | n/a |
| N1_own_effect (uncorrected baseline check, no prior published value for this architecture) | 0.0235 | 0.0093 | 3.918 | 0.0005 | n/a | 1.481 | n/a |
| N2_own_effect | 0.0062 | 0.0033 | 2.856 | 0.0080 | 0.0160 | 1.079 | True |
| interference_N2_vs_N1 | 0.0062 | 0.0235 | 5.257 | 0.0000 | 0.0000 | 1.987 | True |
| S10_experts_N2_vs_neural_raw_N2 | 0.0062 | 0.0053 | 0.632 | 0.5323 | 0.5323 | 0.239 | False |

## Verdict
N=2 naive-baseline sanity check passed (clean, not inflated): True.
N=1 (fresh rerun) mean: 0.0235 (new architecture, no prior published value).
N=2 own effect (corrected): True.
Interference (N2 < N1, corrected): True.
S10 supported (experts N2 significantly LARGER than neural_raw N2, corrected): False.
