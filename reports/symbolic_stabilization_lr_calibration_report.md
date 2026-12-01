# Symbolic Stabilization: Learning-Rate-Calibrated Optimizer Comparison (S13)

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_lr_calibration_architecture.md before any of the data below was collected. Phase 1 (calibration sweep) selected lr mechanically via a fixed rule.

## Phase 1: selected lr = 0.0003

## Phase 2: Primary family (Holm-corrected)

| test | group A mean | group B mean | stat | raw p | holm p | significant |
|---|---:|---:|---:|---:|---:|---|
| S13_DiD_vs_hidden_layers0 | 0.0537 | 0.0707 | 3.091 | 0.0020 | 0.0040 | True |
| S13_DiD_vs_linear_raw | 0.0707 | 0.0598 | -2.037 | 0.0417 | 0.0417 | True |

## Secondary (uncorrected)

| test | group A mean | group B mean | stat | raw p | Cohen's d |
|---|---:|---:|---:|---:|---:|
| N2_naive_baseline_sanity_check | 0.0211 | 0.0077 | 2.557 | 0.0163 | 0.966 |
| N1_own_effect | 0.1120 | 0.0361 | 9.169 | 0.0000 | 3.465 |
| N2_own_effect | 0.0414 | 0.0211 | 3.257 | 0.0029 | 1.231 |
| interference_N2_vs_N1 | 0.0414 | 0.1120 | -13.467 | 0.0000 | -5.090 |

## Retention ratios (descriptive)

| condition | N1 | N2 | retention ratio |
|---|---:|---:|---:|
| linear_raw (delta rule, lr=0.015, target_update=50) | 0.1099 | 0.0501 | 0.4557 |
| Adam, lr=0.0003 calibrated, target_update=50 (this experiment) | 0.1120 | 0.0414 | 0.3691 |
| hidden_layers=0 (Adam, lr=1e-3, target_update=200) | 0.0645 | 0.0108 | 0.1670 |

## Verdict
Differs from hidden_layers=0 (corrected): True.
Differs from linear_raw (corrected): True.
Reading: this condition differs from both references even after calibration; neither factor alone explains it cleanly.
