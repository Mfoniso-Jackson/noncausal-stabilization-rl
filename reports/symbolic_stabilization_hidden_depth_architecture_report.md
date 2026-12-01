# Symbolic Stabilization: Does Hidden-Layer Depth Drive Interference Severity?

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_hidden_depth_architecture.md before any of the data below was collected. hidden_layers=2 is reused from already-committed neural_raw data (architecturally identical). Holm-Bonferroni correction applied across the 3-test primary family; all other tests reported uncorrected as manipulation/exploratory checks.

## Primary family (Holm-corrected)

| test | group A mean | group B mean | stat | raw p | holm p | Cohen's d | significant |
|---|---:|---:|---:|---:|---:|---:|---|
| depth0_N2_own_effect | 0.0108 | 0.0077 | 2.311 | 0.0284 | 0.0568 | 0.873 | False |
| depth1_N2_own_effect | 0.0071 | 0.0047 | 1.472 | 0.1523 | 0.1523 | 0.556 | False |
| S11_DiD_depth0_vs_depth2 | 0.0537 | 0.0212 | -7.549 | 0.0000 | 0.0000 | n/a | True |

## Secondary / exploratory (uncorrected)

| test | group A mean | group B mean | stat | raw p | Cohen's d |
|---|---:|---:|---:|---:|---:|
| depth0_N1_own_effect | 0.0645 | 0.0166 | 10.680 | 0.0000 | 4.037 |
| depth1_N1_own_effect | 0.0317 | 0.0099 | 5.714 | 0.0000 | 2.160 |
| depth0_interference_N2_vs_N1 | 0.0108 | 0.0645 | -33.654 | 0.0000 | -12.720 |
| depth1_interference_N2_vs_N1 | 0.0071 | 0.0317 | -7.090 | 0.0000 | -2.680 |
| DiD_depth0_vs_depth1 (exploratory) | 0.0537 | 0.0246 | -7.639 | 0.0000 | n/a |
| DiD_depth1_vs_depth2 (exploratory) | 0.0246 | 0.0212 | -0.632 | 0.5271 | n/a |

## Retention ratios (descriptive)

| hidden_layers | N1 | N2 | retention ratio |
|---:|---:|---:|---:|
| 0 | 0.0645 | 0.0108 | 0.1670 |
| 1 | 0.0317 | 0.0071 | 0.2238 |
| 2 (reused) | 0.0265 | 0.0053 | 0.1987 |

## Verdict
S11 supported (hidden_layers=2 shows a significantly LARGER absolute N1-to-N2 drop than hidden_layers=0, corrected): False.
