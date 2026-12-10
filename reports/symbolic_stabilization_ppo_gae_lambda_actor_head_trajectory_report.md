# Locating PPO's Growth Anomaly: Hidden-Layer Amplification vs. Actor-Head Weighting

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_ppo_gae_lambda_actor_head_trajectory.md before this data was collected. 30 seeds per condition (N=1, N=3), decorrelate arm only, target_symbol=0, validity=0.95, gae_lambda=0.0. Two independent families, each Holm-corrected across its own 3 checkpoints (blocks 5, 15, 30).

## Hidden-delta family: retained/grown hidden-activation-delta norm fraction

| block | N=1 retained | N=3 retained | t | raw p | holm p | Cohen's d | has effect |
|---:|---:|---:|---:|---:|---:|---:|---|
| 5 | 1.0076 | 1.0120 | 0.563 | 0.5756 | 1.0000 | 0.148 | False |
| 15 | 1.0172 | 1.0217 | 0.364 | 0.7171 | 1.0000 | 0.096 | False |
| 30 | 1.0265 | 1.0342 | 0.590 | 0.5574 | 1.0000 | 0.155 | False |

## Actor-head family: retained/grown causal-row norm fraction

| block | N=1 retained | N=3 retained | t | raw p | holm p | Cohen's d | has effect |
|---:|---:|---:|---:|---:|---:|---:|---|
| 5 | 1.0764 | 1.0762 | -0.027 | 0.9784 | 0.9784 | -0.007 | False |
| 15 | 1.1748 | 1.1567 | -1.371 | 0.1756 | 0.3512 | -0.360 | False |
| 30 | 1.2643 | 1.2210 | -3.069 | 0.0033 | 0.0098 | -0.806 | False |

## Reading

Neither family significant -- the growth does not localize to either probed locus; remaining candidates are the critic head or the training dynamics (advantage normalization/clipping), not directly instrumented here
