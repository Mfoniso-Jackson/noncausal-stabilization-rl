# Symbolic Stabilization: Does Capacity-Sharing Interference Generalize to PPO at gae_lambda=0.0? Testing S26

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_ppo_gae_lambda_interference.md before any of the data below was collected. 30 seeds per cell, matching S18's own PPO-specific precedent.

## Results

| test | group A mean | group B mean | stat | raw p | holm p | Cohen's d | bootstrap diff CI | significant |
|---|---:|---:|---:|---:|---:|---:|---|---|
| N1_own_effect | 0.0091 | 0.0057 | 4.142 | 0.0001 | 0.0002 | 1.088 | [0.0018, 0.0049] | True |
| N2_own_effect | 0.0322 | 0.0213 | 3.257 | 0.0019 | 0.0019 | 0.855 | [0.0046, 0.0172] | True |
| interference_N2_vs_N1 | 0.0322 | 0.0091 | 8.316 | 0.0000 | 0.0000 | 2.184 | [0.0180, 0.0285] | True |

## Reading

N1 and N2 both replicate -- capacity-sharing interference generalizes to PPO (partially, like linear_raw/recurrent_gru) if the interference_N2_vs_N1 test is also significant in the shrinking direction
