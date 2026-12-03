# Formal Shared-Capacity (Rescorla-Wagner-Style) Model: Fit and Held-Out Predictions

## Pre-registration
Model form, data split, and scoring criteria were written and committed in docs/symbolic_stabilization_mechanistic_model.md before this analysis was run. Re-analysis of already-collected data; no new RL training.

## Fitted parameters

| parameter | fit on | value | SE |
|---|---|---:|---:|
| s (shape discount per added slot) | symmetric N=1..7 dose-response, 105 raw observations | 0.9135 | 0.0030 |
| gamma (salience convexity) | companion-validity axis (N=2), 45 raw observations | 2.2735 | 0.0617 |

## Symmetric dose-response: observed vs. model-predicted (V1(0.95)=0.10989, s fit above; gamma plays no role here)

| N | observed mean | model predicted |
|---:|---:|---:|
| 1 | 0.1099 | 0.1099 |
| 2 | 0.0501 | 0.0502 |
| 3 | 0.0301 | 0.0306 |
| 4 | 0.0208 | 0.0209 |
| 5 | 0.0158 | 0.0153 |
| 6 | 0.0119 | 0.0116 |
| 7 | 0.0091 | 0.0091 |

## Companion-validity axis (N=2, target=0.95): observed vs. model-predicted (gamma fit above)

| companion validity | observed mean | model predicted |
|---:|---:|---:|
| 0.0 | 0.0978 | 0.1004 |
| 0.5 | 0.0815 | 0.0815 |
| 0.95 | 0.0501 | 0.0502 |

## Descriptive model comparison (exploratory, not a hypothesis test)

| model | free params | AIC | BIC |
|---|---:|---:|---:|
| shared-capacity (this model) | 1 (s; gamma unused on this axis) | -1325.2958 | -1322.6418 |
| power law (a * N^b), re-fit on this script's own pooled data | 2 (a=0.110433, b=-1.195692) | -1292.8938 | -1287.5858 |

## Held-out prediction 1: S19 transfer (target validity 0.5, companion 0.95, N=2)

Predicted retention ratio D = 0.1723, predicted magnitude V = 0.01067 (using V1(0.5)=0.06193, independently established, not fit here).
Observed magnitude V = 0.02136.
Relative error = 0.5005 (fixed threshold: 0.25).
**Verdict: NOT SUPPORTED.**

## Held-out prediction 2: S9/S20 invariance (does noise change the retention ratio?)

Model's zero-order prediction: the retention ratio D is unchanged by reward noise (the model has no mechanism connecting noise to either s or alpha). Section 7.23 (S20) already found, with real statistical power (40 seeds/cell), that the 95% bootstrap CI on the retention-ratio difference is [0.0211, 0.0721], excluding zero -- a real, significant difference.
**Verdict: REJECTED** (the model's invariance prediction is falsified by the already-established S20 result).

## Summary verdict
Prediction 1 (S19 transfer): NOT SUPPORTED.
Prediction 2 (S9/S20 invariance): REJECTED.
