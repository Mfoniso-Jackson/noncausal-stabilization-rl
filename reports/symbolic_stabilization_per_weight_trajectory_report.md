# Per-Weight Update Trajectory Inspection (S23)

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_per_weight_trajectory.md before this data was collected. 30 seeds per optimizer, N=2 decorrelate arm only, target_symbol=0, validity=0.95. Checkpoints at blocks 5, 15, 30 (of 30 total intervention blocks) form one Holm-corrected family for the primary retained-weight-norm-fraction metric.

## Primary: retained weight-column norm fraction (||w_col|| relative to intervention start)

| block | SGD retained | RMSprop retained | t | raw p | holm p | Cohen's d | has effect |
|---:|---:|---:|---:|---:|---:|---:|---|
| 5 | 1.0179 | 0.9907 | -5.264 | 0.0000 | 0.0000 | -1.382 | True |
| 15 | 0.9945 | 0.8569 | -15.184 | 0.0000 | 0.0000 | -3.988 | True |
| 30 | 0.8671 | 0.5498 | -22.318 | 0.0000 | 0.0000 | -5.861 | True |

## Secondary, descriptive only: mean per-block gradient-column L2 norm

| block | SGD mean |grad| | RMSprop mean |grad| |
|---:|---:|---:|
| 5 | 0.010332 | 0.008489 |
| 15 | 0.012280 | 0.011663 |
| 30 | 0.015765 | 0.014189 |

## Verdict
SGD retains significantly more of the decorrelated symbol's input weight than RMSprop by the end of intervention (block 30, Holm-corrected), matching S22's N=2 own-effect direction: True.
