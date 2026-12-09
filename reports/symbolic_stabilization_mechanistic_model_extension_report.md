# Extended Shared-Capacity Model: Role Asymmetry and Uncertainty (S25)

## Pre-registration
Model extensions, new data requirements, and scoring criteria were written and committed in docs/symbolic_stabilization_mechanistic_model_extension.md before this analysis was run and before the new noise=0.3 data was collected.

## Fitted parameters

| parameter | fit on | value | SE |
|---|---|---:|---:|
| s (shape discount per added slot) | symmetric N=1..7 dose-response, 105 raw observations (jointly with w) | 0.9193 | 0.0075 |
| w (role-asymmetry: competitor salience weight relative to self) | same data, jointly with s | 1.0248 | 0.0298 |
| gamma (salience convexity) | companion-validity axis (N=2), with (s, w) fixed | 2.2601 | 0.0665 |
| eta (uncertainty effect on retention ratio) | noise axis (0.0, 0.6), with (s, w, gamma) fixed | 0.1597 | 0.0108 |

## Descriptive model comparison on the dose-response fit (not a pass/fail test)

| model | free params | AIC | BIC |
|---|---:|---:|---:|
| original (s only) | 1 | -1325.2958 | -1322.6418 |
| extended (s, w jointly) | 2 | -1324.0048 | -1318.6968 |

## Held-out test 1: role-asymmetry extension (target-validity axis, 3 non-redundant points)

| target validity | predicted V | observed V | relative error | supported (<=25%) |
|---:|---:|---:|---:|---|
| 0.5 | 0.0106 | 0.0214 | 50.4% | False |
| 0.65 | 0.0209 | 0.0292 | 28.2% | False |
| 0.8 | 0.0341 | 0.0385 | 11.5% | True |

**Verdict: PARTIALLY SUPPORTED** (1/3 points within tolerance).

## Held-out test 2: uncertainty extension (noise=0.3, new data)

Predicted retention ratio at noise=0.3: 0.4758 (47.58%).
Observed retention ratio at noise=0.3: 0.4688 (46.88%).
Relative error: 1.5% (fixed threshold: 25%).
**Verdict: SUPPORTED.**

## Summary verdict
Role-asymmetry extension: PARTIALLY SUPPORTED.
Uncertainty extension: SUPPORTED.
