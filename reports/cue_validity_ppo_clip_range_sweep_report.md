# PPO Clip-Range Sweep

## Pre-registration
Design and criteria were written and committed in docs/cue_validity_ppo_clip_range_sweep.md before this data was collected.

## Primary analysis (4 cells, Holm-corrected as one family)

| clip_eps | validity | decorrelate | naive (total-matched) | t | p | Cohen's d | holm p | predicted direction | significant |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0.1 | 0.5 | 0.0185 | 0.0130 | 1.887 | 0.0696 | 0.713 | 0.2785 | True | False |
| 0.1 | 0.95 | 0.0185 | 0.0143 | 1.567 | 0.1283 | 0.592 | 0.3848 | True | False |
| 0.05 | 0.5 | 0.0263 | 0.0225 | 1.231 | 0.2286 | 0.465 | 0.4572 | True | False |
| 0.05 | 0.95 | 0.0277 | 0.0313 | -1.015 | 0.3190 | -0.383 | 0.4572 | False | False |

## Diagnostic: final policy entropy

| clip_eps | validity | decorrelate final entropy | naive final entropy |
|---:|---:|---:|---:|
| 0.1 | 0.5 | 0.1068 | 0.0853 |
| 0.1 | 0.95 | 0.0755 | 0.0813 |
| 0.05 | 0.5 | 0.1557 | 0.1391 |
| 0.05 | 0.95 | 0.1360 | 0.1622 |

## Verdict: NO CELL SURVIVES CORRECTION

At least one cell significant after Holm correction, in the predicted direction: False.
