# The Advantage-Std Ablation, Repeated at Higher Power

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_ppo_advantage_std_ablation_repeat.md before any of the data below was collected. 60 fresh seeds per condition, fully disjoint from the first attempt; both N=1 and N=3 pinned to the identical fixed normalization divisor (0.2313), unchanged from Section 7.38.

## Results

| test | group A mean | group B mean | stat | raw p | holm/adj p | Cohen's d | bootstrap diff CI | significant |
|---|---:|---:|---:|---:|---:|---:|---|---|
| ablation_N1_own_effect | 0.0081 | 0.0070 | 1.740 | 0.0845 | 0.1691 | 0.320 | [-0.0002, 0.0023] | False |
| ablation_N3_own_effect | 0.0494 | 0.0426 | 1.729 | 0.0864 | 0.1691 | 0.318 | [-0.0008, 0.0147] | False |
| ablation_interference_N3_vs_N1 | 0.0494 | 0.0081 | 13.812 | 0.0000 | 0.0000 | 2.543 | [0.0355, 0.0473] | True |

## Reading

A manipulation check failed again, even at 60 seeds -- not a power problem this time, but a sign that pinning the divisor genuinely changes N=3's own training dynamics in some way unrelated to the interference question. Requires its own diagnosis before any further attempt at this specific ablation design.
