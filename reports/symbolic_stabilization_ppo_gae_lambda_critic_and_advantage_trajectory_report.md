# Locating PPO's Growth Anomaly: Critic Head and Advantage-Normalization Dynamics

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_ppo_gae_lambda_critic_and_advantage_trajectory.md before this data was collected. 30 seeds per condition (N=1, N=3), decorrelate arm only, target_symbol=0, validity=0.95, gae_lambda=0.0. Two independent families, each Holm-corrected across its own 3 checkpoints (blocks 5, 15, 30).

## Critic-probe family: retained/grown critic value-difference fraction

| block | N=1 | N=3 | t | raw p | holm p | Cohen's d | has effect |
|---:|---:|---:|---:|---:|---:|---:|---|
| 5 | 0.8082 | 0.8073 | -0.017 | 0.9868 | 1.0000 | -0.004 | False |
| 15 | 0.5678 | 0.6073 | 0.436 | 0.6646 | 1.0000 | 0.114 | False |
| 30 | 0.3756 | 0.3184 | -0.780 | 0.4384 | 1.0000 | -0.205 | False |

## Advantage-std family: raw (pre-normalization) advantage batch standard deviation

| block | N=1 | N=3 | t | raw p | holm p | Cohen's d | has effect |
|---:|---:|---:|---:|---:|---:|---:|---|
| 5 | 0.2385 | 0.1851 | -17.077 | 0.0000 | 0.0000 | -4.485 | True |
| 15 | 0.2286 | 0.1868 | -18.410 | 0.0000 | 0.0000 | -4.835 | True |
| 30 | 0.2267 | 0.2039 | -9.631 | 0.0000 | 0.0000 | -2.529 | True |

## Secondary, descriptive only: raw advantage batch mean

| block | N=1 mean | N=3 mean |
|---:|---:|---:|
| 5 | -0.002794 | -0.001164 |
| 15 | -0.002934 | -0.001892 |
| 30 | 0.001401 | -0.000259 |

## Reading

Advantage-std family significant (N=3 smaller), critic-probe family not -- supports the implicit-amplification hypothesis without the critic itself persisting more
