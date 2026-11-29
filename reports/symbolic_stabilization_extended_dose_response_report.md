# Symbolic Stabilization: Extended Dose-Response (N=4, N=5)

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_extended_dose_response.md before any of the data below was collected. Holm-Bonferroni correction applied across the full 9-test family.

## Results

| test | group A mean | group B mean | t | raw p | holm p | Cohen's d | significant |
|---|---:|---:|---:|---:|---:|---:|---|
| own_effect_N4_symbol_0 | 0.0208 | 0.0032 | 31.942 | 0.0000 | 0.0000 | 12.073 | True |
| own_effect_N4_symbol_1 | 0.0197 | 0.0026 | 23.188 | 0.0000 | 0.0000 | 8.764 | True |
| own_effect_N5_symbol_0 | 0.0158 | 0.0031 | 22.858 | 0.0000 | 0.0000 | 8.639 | True |
| own_effect_N5_symbol_1 | 0.0151 | 0.0024 | 23.070 | 0.0000 | 0.0000 | 8.720 | True |
| N4_vs_N3 | 0.0208 | 0.0301 | -14.025 | 0.0000 | 0.0000 | -5.301 | True |
| N5_vs_N4 | 0.0158 | 0.0208 | -9.563 | 0.0000 | 0.0000 | -3.615 | True |
| N5_vs_N1 | 0.0158 | 0.1099 | -97.559 | 0.0000 | 0.0000 | -36.874 | True |
| symmetry_check_N4 | 0.0208 | 0.0197 | 1.500 | 0.1448 | 0.2897 | 0.567 | False |
| symmetry_check_N5 | 0.0158 | 0.0151 | 1.474 | 0.1517 | 0.2897 | 0.557 | False |

## Dose-response summary
N=1: 0.1099
N=2: 0.0501 (from docs/symbolic_stabilization_identity_experiment.md)
N=3: 0.0301
N=4: 0.0208
N=5: 0.0158

N=4 different from N=3 (corrected): True.
N=5 different from N=4 (corrected): True.
N=5 different from N=1 (corrected): True.
Symmetry holds at N=4 (corrected, expected False): False.
Symmetry holds at N=5 (corrected, expected False): False.
