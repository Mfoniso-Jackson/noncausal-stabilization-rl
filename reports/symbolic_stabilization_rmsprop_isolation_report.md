# Symbolic Stabilization: Isolating Adam's Adaptive Normalization from Momentum (S17)

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_rmsprop_isolation_architecture.md before any of the data below was collected. Phase 1 (calibration sweep) selected lr mechanically via a fixed rule.

## Phase 1: selected lr = 0.0003

## Phase 2: Primary family (Holm-corrected)

| test | group A mean | group B mean | stat | raw p | holm p | significant |
|---|---:|---:|---:|---:|---:|---|
| S17_DiD_vs_SGD_momentum0 | 0.0557 | 0.0727 | 1.900 | 0.0574 | 0.0574 | False |
| S17_DiD_vs_linear_raw | 0.0598 | 0.0727 | 3.285 | 0.0010 | 0.0020 | True |

## Secondary (uncorrected)

| test | group A mean | group B mean | stat | raw p | Cohen's d |
|---|---:|---:|---:|---:|---:|
| N2_naive_baseline_sanity_check | 0.0210 | 0.0077 | 2.618 | 0.0141 | 0.989 |
| N1_own_effect | 0.1147 | 0.0358 | 9.846 | 0.0000 | 3.722 |
| N2_own_effect | 0.0420 | 0.0210 | 3.800 | 0.0007 | 1.436 |
| interference_N2_vs_N1 | 0.0420 | 0.1147 | -19.042 | 0.0000 | -7.197 |

## Retention ratios (descriptive)

| condition | N1 | N2 | retention ratio |
|---|---:|---:|---:|
| linear_raw (delta rule, lr=0.015, target_update=50) | 0.1099 | 0.0501 | 0.4557 |
| SGD, momentum=0, calibrated | 0.1052 | 0.0496 | 0.4709 |
| RMSprop, momentum=0, lr=0.0003 calibrated (this experiment) | 0.1147 | 0.0420 | 0.3659 |
| Adam, lr calibrated | 0.1120 | 0.0414 | 0.3691 |

## Verdict
Differs from SGD momentum=0 (corrected): False.
Differs from linear_raw (corrected): True.
Reading: ambiguous/inconsistent: does not differ from SGD but differs from linear_raw -- requires diagnosis before a reading is offered.
