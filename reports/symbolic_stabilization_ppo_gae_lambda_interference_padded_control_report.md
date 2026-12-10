# Padded-Shape Control for S26's Growth Anomaly

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_ppo_gae_lambda_interference_padded_control.md before any of the data below was collected. 30 fresh seeds for the padded condition; true N=1/N=2 values reused from S26's own committed checkpoint, following Section 7.3's precedent.

## Results

| test | group A mean | group B mean | stat | raw p | holm/adj p | Cohen's d | bootstrap diff CI | significant |
|---|---:|---:|---:|---:|---:|---:|---|---|
| padded_decorrelate_vs_true_n1 | 0.0116 | 0.0091 | 2.357 | 0.0218 | 0.0218 | 0.619 | [0.0005, 0.0045] | True |
| padded_naive_vs_true_n1 | 0.0107 | 0.0057 | 5.363 | 0.0000 | 0.0000 | 1.408 | [0.0033, 0.0068] | True |
| padded_own_effect | 0.0116 | 0.0107 | 0.736 | 0.4644 | 0.4644 | 0.193 | [-0.0014, 0.0030] | False |
| padded_decorrelate_vs_true_n2 | 0.0116 | 0.0322 | -7.332 | 0.0000 | 0.0000 | -1.925 | [-0.0263, -0.0154] | True |

Note: only the first two rows (`padded_decorrelate_vs_true_n1`, `padded_naive_vs_true_n1`) are Holm-corrected as the primary family. `padded_own_effect` is an uncorrected manipulation check; `padded_decorrelate_vs_true_n2` is an uncorrected, purely descriptive comparison.

## Reading

Both arms inflate under shape alone (an uninformative dummy companion) -- supports the measurement-scale-artifact hypothesis flagged in Section 7.30: S26's raw growth reading is confounded by shape and is not evidence of genuine facilitation without further correction
