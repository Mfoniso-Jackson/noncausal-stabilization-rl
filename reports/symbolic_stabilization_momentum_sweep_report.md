# Symbolic Stabilization: Is Momentum's Effect on Retention Graded or a Step Function? (S15)

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_momentum_sweep_architecture.md before any of the data below was collected. momentum=0 and Adam-calibrated data are reused from already-committed results rather than rerun.

## Selected learning rates: {0.5: 0.01, 0.9: 0.001}

## Primary family (Holm-corrected)

| test | group A mean | group B mean | stat | raw p | holm p | significant |
|---|---:|---:|---:|---:|---:|---|
| S15_m0.5_DiD_vs_momentum0 | 0.0557 | 0.0621 | 0.637 | 0.5244 | 1.0000 | False |
| S15_m0.5_DiD_vs_adam_calibrated | 0.0621 | 0.0707 | 1.073 | 0.2834 | 0.8503 | False |
| S15_m0.9_DiD_vs_momentum0 | 0.0557 | 0.0559 | 0.015 | 0.9879 | 1.0000 | False |
| S15_m0.9_DiD_vs_adam_calibrated | 0.0559 | 0.0707 | 1.531 | 0.1258 | 0.5031 | False |

## Secondary (uncorrected)

| test | group A mean | group B mean | stat | raw p | Cohen's d |
|---|---:|---:|---:|---:|---:|
| m0.5_N2_naive_baseline_sanity_check | 0.0215 | 0.0285 | -0.888 | 0.3824 | -0.335 |
| m0.5_N1_own_effect | 0.1040 | 0.0358 | 9.051 | 0.0000 | 3.421 |
| m0.5_N2_own_effect | 0.0419 | 0.0215 | 3.529 | 0.0015 | 1.334 |
| m0.5_interference_N2_vs_N1 | 0.0419 | 0.1040 | -10.341 | 0.0000 | -3.908 |
| m0.9_N2_naive_baseline_sanity_check | 0.0286 | 0.0285 | 0.003 | 0.9979 | 0.001 |
| m0.9_N1_own_effect | 0.1056 | 0.0412 | 7.328 | 0.0000 | 2.770 |
| m0.9_N2_own_effect | 0.0497 | 0.0286 | 2.627 | 0.0138 | 0.993 |
| m0.9_interference_N2_vs_N1 | 0.0497 | 0.1056 | -6.873 | 0.0000 | -2.598 |

## Retention ratios across the full momentum dose-response (descriptive)

| condition | retention ratio |
|---|---:|
| linear_raw (reference) | 0.4557 |
| SGD, momentum=0.0 (reused) | 0.4709 |
| SGD, momentum=0.5 (this experiment) | 0.4027 |
| SGD, momentum=0.9 (this experiment) | 0.4710 |
| Adam, calibrated (reused, momentum + adaptive normalization) | 0.3691 |
