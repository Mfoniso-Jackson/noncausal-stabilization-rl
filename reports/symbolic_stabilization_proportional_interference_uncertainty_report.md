# Symbolic Stabilization: A Properly-Powered Test of Proportional Interference Under Uncertainty (S20)

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_proportional_interference_uncertainty.md before any of the data below was collected. All four cells run fresh at 40 seeds each, deliberately not reusing Section 7.9's committed cells.

## Primary family

| test | group A | group B | stat | p / bootstrap CI | holm p | significant |
|---|---:|---:|---:|---|---:|---|
| absolute_DiD_replication | 0.0606 | 0.0197 | -43.694 | p=0.000000 | 0.000000 | True |
| S20_proportional_bootstrap | ratio@noise0=0.4511 | ratio@noise0.6=0.4975 | diff=0.0464 | CI=[0.0211, 0.0721] | -- | True |

## Secondary (uncorrected manipulation checks)

| test | group A mean | group B mean | stat | raw p | Cohen's d |
|---|---:|---:|---:|---:|---:|
| N1_noise0_own_effect | 0.1104 | 0.0078 | 100.546 | 0.0000 | 22.769 |
| N1_noise6_own_effect | 0.0393 | 0.0035 | 54.003 | 0.0000 | 12.229 |
| N2_noise0_own_effect | 0.0498 | 0.0031 | 85.697 | 0.0000 | 19.406 |
| N2_noise6_own_effect | 0.0195 | 0.0023 | 32.589 | 0.0000 | 7.380 |

## Retention ratios (descriptive)

| noise | N1 | N2 | retention ratio |
|---:|---:|---:|---:|
| 0.0 | 0.1104 | 0.0498 | 0.4511 |
| 0.6 | 0.0393 | 0.0195 | 0.4975 |

## Verdict
Absolute DiD replicates (corrected): True.
Proportional bootstrap test significant: True.
Reading: S20 supported: uncertainty modulates interference in both absolute and proportional terms -- the retention ratio itself differs significantly by noise level.
