# PPO Learning-Rate Sweep

## Pre-registration
Design and criteria were written and committed in docs/cue_validity_ppo_learning_rate_sweep.md before this data was collected.

## Primary analysis (4 cells, Holm-corrected as one family)

| lr | validity | decorrelate | naive (total-matched) | t | p | Cohen's d | holm p | predicted direction | significant |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0.0001 | 0.5 | 0.0650 | 0.0718 | -0.616 | 0.5432 | -0.233 | 1.0000 | False | False |
| 0.0001 | 0.95 | 0.0930 | 0.0664 | 1.842 | 0.0761 | 0.696 | 0.3046 | True | False |
| 3e-05 | 0.5 | 0.0250 | 0.0316 | -0.646 | 0.5235 | -0.244 | 1.0000 | False | False |
| 3e-05 | 0.95 | 0.0401 | 0.0302 | 1.467 | 0.1536 | 0.554 | 0.4607 | True | False |

## Diagnostic: final policy entropy (is the policy actually less converged?)

| lr | validity | decorrelate final entropy | naive final entropy |
|---:|---:|---:|---:|
| 0.0001 | 0.5 | 0.6381 | 0.6797 |
| 0.0001 | 0.95 | 0.6266 | 0.7484 |
| 3e-05 | 0.5 | 1.3202 | 1.3142 |
| 3e-05 | 0.95 | 1.3087 | 1.3116 |

## Verdict: NO CELL SURVIVES CORRECTION

At least one cell significant after Holm correction, in the predicted direction: False.
