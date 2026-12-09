# Target-Validity Sweep (S24)

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_target_validity_sweep.md before this data was collected. Two new interior target-validity points (0.65, 0.8), companion fixed at 0.95; 0.5 and 0.95 reused unchanged from Sections 7.2/7.22.

## Descriptive: N1/N2/drop/retention ratio across all four ordered points

| target validity | N1 | N2 | absolute drop | retention ratio |
|---:|---:|---:|---:|---:|
| 0.5 | 0.0619 | 0.0214 | 0.0406 | 34.5% |
| 0.65 | 0.0777 | 0.0292 | 0.0486 | 37.5% |
| 0.8 | 0.0931 | 0.0385 | 0.0546 | 41.4% |
| 0.95 | 0.1099 | 0.0501 | 0.0598 | 45.6% |

## Primary: consecutive-pair DiD on the absolute drop (Holm-corrected, 3 cells)

| pair | drop (lo) | drop (hi) | z | raw p | holm p | significant |
|---|---:|---:|---:|---:|---:|---|
| 0.5_vs_0.65 | 0.0406 | 0.0486 | 5.239 | 0.0000 | 0.0000 | True |
| 0.65_vs_0.8 | 0.0486 | 0.0546 | 3.836 | 0.0001 | 0.0003 | True |
| 0.8_vs_0.95 | 0.0546 | 0.0598 | 3.719 | 0.0002 | 0.0003 | True |

## Secondary, uncorrected: own-effect checks at the two new validity levels

| target validity | decorrelate | naive | t | p | Cohen's d |
|---:|---:|---:|---:|---:|---:|
| 0.65 | 0.0292 | 0.0035 | 28.301 | 0.0000 | 10.697 |
| 0.8 | 0.0385 | 0.0035 | 37.864 | 0.0000 | 14.311 |

## Verdict
Consistent direction across all three consecutive pairs: True.
At least one pair survives Holm correction: True.
Monotonic (consistent direction AND at least one significant pair): True.
