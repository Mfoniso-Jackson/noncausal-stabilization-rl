# Continuous Hidden State, Observation, and Action: Own-Effect and Interference

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_continuous_control_topology.md before this data was collected. 30 seeds per condition, batched REINFORCE-with-baseline Gaussian-policy agent. 3-test family, Holm-corrected.

## Results

| test | group A mean | group B mean | t | raw p | holm p | Cohen's d | significant |
|---|---:|---:|---:|---:|---:|---:|---|
| N1_own_effect | 1.1110 | 0.2423 | 15.780 | 0.0000 | 0.0000 | 4.144 | True |
| N2_own_effect | 0.5187 | 0.2550 | 4.456 | 0.0000 | 0.0000 | 1.170 | True |
| interference_N2_vs_N1 | 0.5187 | 1.1110 | -9.546 | 0.0000 | 0.0000 | -2.507 | True |

## Reading
Own-effect replicates at N=1 and N=2 under continuous control; interference shrinks N2 vs N1 (standard direction, matching every architecture except PPO at gae_lambda=0.0).
