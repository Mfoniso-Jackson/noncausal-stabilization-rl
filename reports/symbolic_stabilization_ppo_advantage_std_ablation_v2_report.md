# A Narrower Causal Ablation: Pin the Divisor Only During Intervention

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_ppo_advantage_std_ablation_v2.md before any of the data below was collected. 30 fresh seeds per condition; acquisition trains with each condition's own natural adaptive normalization; only the intervention phase pins both N=1 and N=3 to the identical fixed divisor (0.2313).

## Results

| test | group A mean | group B mean | stat | raw p | holm/adj p | Cohen's d | bootstrap diff CI | significant |
|---|---:|---:|---:|---:|---:|---:|---|---|
| ablation_N1_own_effect | 0.0087 | 0.0069 | 2.369 | 0.0212 | 0.0424 | 0.622 | [0.0003, 0.0033] | True |
| ablation_N3_own_effect | 0.0556 | 0.0464 | 1.831 | 0.0723 | 0.0723 | 0.481 | [-0.0005, 0.0189] | False |
| ablation_interference_N3_vs_N1 | 0.0556 | 0.0087 | 13.611 | 0.0000 | 0.0000 | 3.574 | [0.0406, 0.0537] | True |

## Reading

A manipulation check failed again, even with the narrower intervention-only design -- this rules out 'whole-run disruption' as the full explanation for the prior attempts' failures, and calls for retiring this specific ablation approach rather than a third redesign. The causal question is reported as not resolvable by directly pinning the divisor at all.
