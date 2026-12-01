# Symbolic Stabilization: Does the Optimizer/Update-Rule Drive Interference Severity?

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_optimizer_architecture.md before any of the data below was collected. hidden_layers=0 and linear_raw data are reused from already-committed results rather than rerun.

## Primary family (Holm-corrected)

| test | group A mean | group B mean | stat | raw p | holm p | significant |
|---|---:|---:|---:|---:|---:|---|
| S12_DiD_vs_hidden_layers0 | 0.0537 | 0.0116 | -9.869 | 0.0000 | 0.0000 | True |
| S12_DiD_vs_linear_raw | 0.0116 | 0.0598 | 11.843 | 0.0000 | 0.0000 | True |

## Secondary (uncorrected)

| test | group A mean | group B mean | stat | raw p | Cohen's d |
|---|---:|---:|---:|---:|---:|
| N2_naive_baseline_sanity_check | 0.0072 | 0.0077 | -0.262 | 0.7953 | -0.099 |
| N1_own_effect | 0.0183 | 0.0156 | 0.488 | 0.6291 | 0.185 |
| N2_own_effect | 0.0067 | 0.0072 | -0.309 | 0.7592 | -0.117 |
| interference_N2_vs_N1 | 0.0067 | 0.0183 | -2.925 | 0.0068 | -1.105 |

## Retention ratios (descriptive)

| condition | N1 | N2 | retention ratio |
|---|---:|---:|---:|
| linear_raw (delta rule, lr=0.015, target_update=50) | 0.1099 | 0.0501 | 0.4557 |
| Adam, linear_raw hyperparams (this experiment) | 0.0183 | 0.0067 | 0.3654 |
| hidden_layers=0 (Adam, neural_raw hyperparams) | 0.0645 | 0.0108 | 0.1670 |

## Verdict
Differs from hidden_layers=0 (corrected): True.
Differs from linear_raw (corrected): True.
Reading: this condition differs from both references; neither factor alone explains it cleanly.
