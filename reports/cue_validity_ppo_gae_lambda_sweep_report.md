# PPO GAE-Lambda Sweep

## Pre-registration
Design and criteria were written and committed in docs/cue_validity_ppo_gae_lambda_sweep.md before this data was collected.

## Primary analysis (4 cells, Holm-corrected as one family)

| gae_lambda | validity | decorrelate | naive (total-matched) | t | p | Cohen's d | holm p | predicted direction | significant |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0.0 | 0.5 | 0.0091 | 0.0055 | 3.236 | 0.0031 | 1.223 | 0.0124 | True | True |
| 0.0 | 0.95 | 0.0087 | 0.0064 | 1.987 | 0.0568 | 0.751 | 0.1703 | True | False |
| 1.0 | 0.5 | 0.0204 | 0.0164 | 1.495 | 0.1460 | 0.565 | 0.1703 | True | False |
| 1.0 | 0.95 | 0.0205 | 0.0152 | 1.828 | 0.0783 | 0.691 | 0.1703 | True | False |

## Diagnostic: final policy entropy

| gae_lambda | validity | decorrelate final entropy | naive final entropy |
|---:|---:|---:|---:|
| 0.0 | 0.5 | 0.0383 | 0.0382 |
| 0.0 | 0.95 | 0.0435 | 0.0459 |
| 1.0 | 0.5 | 0.0787 | 0.0938 |
| 1.0 | 0.95 | 0.0748 | 0.0847 |

## Verdict: WORKING CONFIGURATION FOUND

At least one cell significant after Holm correction, in the predicted direction: True.
