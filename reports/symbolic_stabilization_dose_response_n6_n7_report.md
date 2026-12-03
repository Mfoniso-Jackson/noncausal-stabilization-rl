# Symbolic Stabilization: Dose-Response Extension (N=6, N=7)

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_dose_response_n6_n7.md before any of the data below was collected. Holm-Bonferroni correction applied across the full 9-test confirmatory family; the model comparison below is explicitly secondary/exploratory, per the pre-registration.

## Results

| test | group A mean | group B mean | t | raw p | holm p | Cohen's d | significant |
|---|---:|---:|---:|---:|---:|---:|---|
| own_effect_N6_symbol_0 | 0.0119 | 0.0025 | 26.084 | 0.0000 | 0.0000 | 9.859 | True |
| own_effect_N6_symbol_1 | 0.0117 | 0.0025 | 17.957 | 0.0000 | 0.0000 | 6.787 | True |
| own_effect_N7_symbol_0 | 0.0091 | 0.0020 | 15.639 | 0.0000 | 0.0000 | 5.911 | True |
| own_effect_N7_symbol_1 | 0.0093 | 0.0021 | 16.816 | 0.0000 | 0.0000 | 6.356 | True |
| N6_vs_N5 | 0.0119 | 0.0158 | -8.996 | 0.0000 | 0.0000 | -3.400 | True |
| N7_vs_N6 | 0.0091 | 0.0119 | -9.259 | 0.0000 | 0.0000 | -3.499 | True |
| N7_vs_N1 | 0.0091 | 0.1099 | -110.690 | 0.0000 | 0.0000 | -41.837 | True |
| symmetry_check_N6 | 0.0119 | 0.0117 | 0.573 | 0.5712 | 1.0000 | 0.217 | False |
| symmetry_check_N7 | 0.0091 | 0.0093 | -0.601 | 0.5530 | 1.0000 | -0.227 | False |

## Dose-response summary
N=1: 0.1099
N=5: 0.0158
N=6: 0.0119
N=7: 0.0091

N=6 different from N=5 (corrected): True.
N=7 different from N=6 (corrected): True.
N=7 different from N=1 (corrected): True.
Symmetry holds at N=6 (corrected, expected False): False.
Symmetry holds at N=7 (corrected, expected False): False.

## Secondary exploratory model comparison (N=1..7, 105 raw observations; symbol 0 only)

Power law: a=0.1104, b=-1.1957, AIC=-1292.9, BIC=-1287.6, R2=0.9960
Power law + floor: a=0.1153, b=-1.0638, d=-0.0054 (SE 0.0010), AIC=-1321.9, BIC=-1314.0, R2=0.9971
AIC difference (floor - power): -29.02
