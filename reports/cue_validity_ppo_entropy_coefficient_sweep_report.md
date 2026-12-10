# PPO Entropy-Coefficient Sweep

## Pre-registration
Design and criteria were written and committed in docs/cue_validity_ppo_entropy_coefficient_sweep.md before this data was collected.

## Primary analysis (4 cells, Holm-corrected as one family)

| entropy_coef | validity | decorrelate | naive (total-matched) | t | p | Cohen's d | holm p | predicted direction | significant |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0.05 | 0.5 | 0.0226 | 0.0215 | 0.321 | 0.7506 | 0.121 | 1.0000 | True | False |
| 0.05 | 0.95 | 0.0252 | 0.0222 | 1.142 | 0.2632 | 0.432 | 1.0000 | True | False |
| 0.1 | 0.5 | 0.0333 | 0.0288 | 1.170 | 0.2520 | 0.442 | 1.0000 | True | False |
| 0.1 | 0.95 | 0.0357 | 0.0302 | 1.150 | 0.2598 | 0.435 | 1.0000 | True | False |

## Diagnostic: final policy entropy (did raising entropy_coef prevent collapse?)

| entropy_coef | validity | decorrelate final entropy | naive final entropy |
|---:|---:|---:|---:|
| 0.05 | 0.5 | 0.0984 | 0.1160 |
| 0.05 | 0.95 | 0.1017 | 0.1057 |
| 0.1 | 0.5 | 0.1449 | 0.1448 |
| 0.1 | 0.95 | 0.1553 | 0.1544 |

## Verdict: NO CELL SURVIVES CORRECTION

At least one cell significant after Holm correction, in the predicted direction: False.
