# Multi-Stage, Partial-Credit Reward Topology: Own-Effect and Interference

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_multistep_causal_topology.md before this data was collected. 30 seeds per condition, DQN-style linear agent at this lineage's established hyperparameters. 3-test family, Holm-corrected.

## Results

| test | group A mean | group B mean | t | raw p | holm p | Cohen's d | significant |
|---|---:|---:|---:|---:|---:|---:|---|
| N1_own_effect | 0.0347 | 0.0172 | 11.257 | 0.0000 | 0.0000 | 2.956 | True |
| N2_own_effect | 0.0124 | 0.0053 | 10.837 | 0.0000 | 0.0000 | 2.846 | True |
| interference_N2_vs_N1 | 0.0124 | 0.0347 | -29.330 | 0.0000 | 0.0000 | -7.702 | True |

## Reading
Own-effect replicates at N=1 and N=2; interference shrinks N2 vs N1 (standard direction, matching every architecture except PPO at gae_lambda=0.0).
