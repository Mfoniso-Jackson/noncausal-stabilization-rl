# Per-Weight Trajectory Inspection of PPO's Growth Anomaly

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_ppo_gae_lambda_per_weight_trajectory.md before this data was collected. 30 seeds per condition (N=1, N=3), decorrelate arm only, target_symbol=0, validity=0.95, gae_lambda=0.0. Checkpoints at blocks 5, 15, 30 (of 30 total intervention blocks) form one Holm-corrected family for the primary retained-weight-column-norm-fraction metric, tracked on net.shared[0].weight's column for the target symbol's feature.

## Primary: retained/grown weight-column norm fraction (||w_col|| relative to intervention start)

| block | N=1 retained | N=3 retained | t | raw p | holm p | Cohen's d | has effect |
|---:|---:|---:|---:|---:|---:|---:|---|
| 5 | 1.0012 | 1.0032 | 0.786 | 0.4353 | 0.6157 | 0.206 | False |
| 15 | 1.0014 | 1.0059 | 1.029 | 0.3079 | 0.6157 | 0.270 | False |
| 30 | 1.0032 | 1.0115 | 1.501 | 0.1389 | 0.4167 | 0.394 | False |

## Secondary, descriptive only: mean per-block gradient-column L2 norm

| block | N=1 mean |grad| | N=3 mean |grad| |
|---:|---:|---:|
| 5 | 0.022847 | 0.032038 |
| 15 | 0.014692 | 0.015451 |
| 30 | 0.012341 | 0.010494 |

## Verdict
N=3 retains/grows significantly more of the decorrelated symbol's own first-layer weight column than N=1 by the end of intervention (block 30, Holm-corrected): False.
Descriptive: N=3's retained fraction exceeds 1.0 at block 30 (active growth, not merely slower decay): True. N=1's retained fraction exceeds 1.0 at block 30: True.
