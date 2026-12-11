# The Narrower Advantage-Std Ablation, Repeated at Higher Power

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_ppo_advantage_std_ablation_v2_repeat.md before any of the data below was collected. 60 fresh seeds per condition, fully disjoint from Section 7.40; same intervention-phase-only fixed divisor (0.2313), unchanged.

## Results

| test | group A mean | group B mean | stat | raw p | holm/adj p | Cohen's d | bootstrap diff CI | significant |
|---|---:|---:|---:|---:|---:|---:|---|---|
| ablation_N1_own_effect | 0.0090 | 0.0070 | 4.257 | 0.0000 | 0.0001 | 0.784 | [0.0011, 0.0030] | True |
| ablation_N3_own_effect | 0.0537 | 0.0464 | 1.883 | 0.0622 | 0.0622 | 0.347 | [-0.0001, 0.0153] | False |
| ablation_interference_N3_vs_N1 | 0.0537 | 0.0090 | 13.705 | 0.0000 | 0.0000 | 2.523 | [0.0385, 0.0512] | True |

## Reading

N3's own-effect size shrank relative to Section 7.40's 0.481 (the shrinking-with-more-seeds signature of a structural confound, as in Section 7.39) -- this specific design is retired rather than attempted again.
