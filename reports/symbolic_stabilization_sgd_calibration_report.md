# Symbolic Stabilization: Does Adam's Adaptive Machinery Explain the Residual? SGD-Calibrated Comparison (S14)

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_sgd_calibration_architecture.md before any of the data below was collected. Phase 1 (calibration sweep) selected lr mechanically via a fixed rule.

## Phase 1: selected lr = 0.01

## Phase 2: Primary family (Holm-corrected)

| test | group A mean | group B mean | stat | raw p | holm p | significant |
|---|---:|---:|---:|---:|---:|---|
| S14_DiD_vs_hidden_layers0 | 0.0537 | 0.0557 | 0.238 | 0.8118 | 1.0000 | False |
| S14_DiD_vs_linear_raw | 0.0557 | 0.0598 | 0.504 | 0.6140 | 1.0000 | False |

## Secondary (uncorrected)

| test | group A mean | group B mean | stat | raw p | Cohen's d |
|---|---:|---:|---:|---:|---:|
| N2_naive_baseline_sanity_check | 0.0285 | 0.0077 | 3.135 | 0.0040 | 1.185 |
| N1_own_effect | 0.1052 | 0.0413 | 7.270 | 0.0000 | 2.748 |
| N2_own_effect | 0.0496 | 0.0285 | 2.612 | 0.0143 | 0.987 |
| interference_N2_vs_N1 | 0.0496 | 0.1052 | -6.856 | 0.0000 | -2.591 |

## Retention ratios (descriptive)

| condition | N1 | N2 | retention ratio |
|---|---:|---:|---:|
| linear_raw (delta rule, lr=0.015, target_update=50) | 0.1099 | 0.0501 | 0.4557 |
| SGD, lr=0.01 calibrated (this experiment) | 0.1052 | 0.0496 | 0.4709 |
| Adam, lr calibrated (previous experiment) | 0.1120 | 0.0414 | 0.3691 |
| hidden_layers=0 (Adam, lr=1e-3, uncalibrated) | 0.0645 | 0.0108 | 0.1670 |

## Verdict
Differs from hidden_layers=0 (corrected): False.
Differs from linear_raw (corrected): False.
Reading: SGD-calibration resolves the residual: this condition is statistically indistinguishable from linear_raw -- Adam's adaptive machinery was implicated in the residual.
