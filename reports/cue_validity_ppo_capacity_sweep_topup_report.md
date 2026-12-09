# PPO Capacity Sweep Seed Top-Up (n=30)

## Pre-registration
Design and criteria were written and committed in docs/cue_validity_ppo_capacity_sweep_topup.md before this data was collected. 15 new seeds (15-29) added to both new widths (16, 64), combined with the original 15 (0-14) for n=30 per cell. Width 32's cells reuse the main comparison's already-collected n=30 data unchanged.

## Capacity curve (total-episode-matched comparison, n=30)

| width | validity | n | decorrelate | naive | t | raw p | holm p | Cohen's d | bootstrap diff CI | has effect |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 16 | 0.5 | 30 | 0.027 | 0.031 | -0.947 | 0.3474 | 1.0000 | -0.249 | [-0.013, 0.004] | False |
| 16 | 0.95 | 30 | 0.028 | 0.031 | -0.678 | 0.5003 | 1.0000 | -0.178 | [-0.012, 0.005] | False |
| 32 | 0.5 | 15 | 0.016 | 0.014 | 0.858 | 0.3980 | 1.0000 | 0.324 | [-0.003, 0.008] | False |
| 32 | 0.95 | 15 | 0.018 | 0.014 | 1.422 | 0.1662 | 0.9970 | 0.537 | [-0.001, 0.009] | False |
| 64 | 0.5 | 30 | 0.008 | 0.009 | -0.164 | 0.8706 | 1.0000 | -0.043 | [-0.003, 0.002] | False |
| 64 | 0.95 | 30 | 0.010 | 0.009 | 0.752 | 0.4553 | 1.0000 | 0.197 | [-0.001, 0.003] | False |

## Verdict
Any width shows a significant effect after correction at n=30: False.
