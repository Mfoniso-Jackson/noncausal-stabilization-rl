# Symbolic Stabilization: Three-Symbol Dose-Response

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_three_symbol_experiment.md before any of the data below was collected. Holm-Bonferroni correction applied across the full 8-test family.

## Results

| test | group A mean | group B mean | t | raw p | holm p | Cohen's d | significant |
|---|---:|---:|---:|---:|---:|---:|---|
| own_effect_symbol_0 | 0.0301 | 0.0026 | 41.635 | 0.0000 | 0.0000 | 15.736 | True |
| own_effect_symbol_1 | 0.0296 | 0.0030 | 39.668 | 0.0000 | 0.0000 | 14.993 | True |
| own_effect_symbol_2 | 0.0284 | 0.0035 | 34.235 | 0.0000 | 0.0000 | 12.940 | True |
| three_symbol_vs_two_symbol | 0.0301 | 0.0501 | -30.294 | 0.0000 | 0.0000 | -11.450 | True |
| three_symbol_vs_single_symbol | 0.0301 | 0.1099 | -76.066 | 0.0000 | 0.0000 | -28.750 | True |
| symmetry_check_symbol0_vs_symbol1 | 0.0301 | 0.0296 | 0.719 | 0.4778 | 0.4778 | 0.272 | False |
| symmetry_check_symbol0_vs_symbol2 | 0.0301 | 0.0284 | 2.363 | 0.0253 | 0.0759 | 0.893 | False |
| symmetry_check_symbol1_vs_symbol2 | 0.0296 | 0.0284 | 2.017 | 0.0533 | 0.1067 | 0.763 | False |

## Dose-response summary
N=1 (single symbol): 0.1099
N=2 (one other valid symbol): 0.0501
N=3 (two other valid symbols): 0.0301

N=3 different from N=2 (corrected): True.
N=3 different from N=1 (corrected): True.
Symmetry holds across all three symbols (corrected, expected all False): [False, False, False].
