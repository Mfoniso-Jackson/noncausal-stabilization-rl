# Does PPO's Growth Anomaly Continue as a Genuine Dose-Response Through N=3?

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_ppo_gae_lambda_n3_extension.md before any of the data below was collected. 30 fresh seeds for N=3; N=1/N=2 values reused from S26's own committed checkpoint.

## Results

| test | group A mean | group B mean | stat | raw p | holm/adj p | Cohen's d | bootstrap diff CI | significant |
|---|---:|---:|---:|---:|---:|---:|---|---|
| N3_own_effect | 0.0574 | 0.0436 | 2.251 | 0.0282 | 0.0282 | 0.591 | [0.0020, 0.0256] | True |
| interference_N3_vs_N2 | 0.0574 | 0.0322 | 4.657 | 0.0000 | 0.0000 | 1.223 | [0.0150, 0.0358] | True |
| interference_N3_vs_N1 | 0.0574 | 0.0091 | 10.168 | 0.0000 | 0.0000 | 2.670 | [0.0394, 0.0576] | True |

Note: only the first two rows (`N3_own_effect`, `interference_N3_vs_N2`) are Holm-corrected as the primary family. `interference_N3_vs_N1` is an uncorrected, purely descriptive comparison.

## Reading

Both tests significant and correctly signed -- the growth anomaly continues as a genuine, monotonic dose-response through N=3, structurally like every other finding in this report, just running in the opposite (growing) direction
