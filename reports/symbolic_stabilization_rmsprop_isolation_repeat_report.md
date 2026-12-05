# Symbolic Stabilization: A Higher-Powered Repeat of the RMSprop Isolation Test (S22)

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_rmsprop_isolation_repeat.md before any of the data below was collected. Both SGD momentum=0 and RMSprop momentum=0 collected fresh at 40 seeds each (S17's own calibration, not recalibrated); linear_raw reused from its original 15-seed committed summaries for the uncorrected continuity check only.

## Primary test

| test | diff (SGD) | diff (RMSprop) | z | p | significant |
|---|---:|---:|---:|---:|---|
| S22_DiD_vs_SGD_momentum0 | 0.0588 | 0.0725 | 2.501 | 0.0124 | True |

## Secondary (uncorrected)

| test | group A mean | group B mean | stat | p | Cohen's d |
|---|---:|---:|---:|---:|---:|
| S22_DiD_vs_linear_raw | n/a | n/a | 5.356 | 0.0000 | n/a |
| sgd_momentum0_N1_own_effect | 0.1088 | 0.0353 | 14.763 | 0.0000 | 3.343 |
| sgd_momentum0_N2_own_effect | 0.0500 | 0.0302 | 4.035 | 0.0001 | 0.914 |
| rmsprop_momentum0_N1_own_effect | 0.1157 | 0.0290 | 22.228 | 0.0000 | 5.034 |
| rmsprop_momentum0_N2_own_effect | 0.0432 | 0.0234 | 6.405 | 0.0000 | 1.450 |
| sgd_momentum0_interference_N2_vs_N1 | 0.0500 | 0.1088 | -11.654 | 0.0000 | -2.639 |
| rmsprop_momentum0_interference_N2_vs_N1 | 0.0432 | 0.1157 | -33.354 | 0.0000 | -7.553 |

## Retention ratios (descriptive, 40 seeds)

| condition | N1 | N2 | retention ratio |
|---|---:|---:|---:|
| linear_raw (delta rule, 15 seeds, reused) | 0.1099 | 0.0501 | 0.4557 |
| SGD, momentum=0, lr=0.01 (40 seeds, fresh) | 0.1088 | 0.0500 | 0.4596 |
| RMSprop, momentum=0, lr=0.0003 (40 seeds, fresh) | 0.1157 | 0.0432 | 0.3733 |

## Verdict
Differs from SGD momentum=0 at 40 seeds (S22_DiD_vs_SGD_momentum0): True.
