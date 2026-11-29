# Symbolic Stabilization: Persistence-by-Symbol-Identity Experiment

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_identity_experiment.md before any of the data below was collected. Holm-Bonferroni correction applied across the full 4-test family.

## Results

| test | group A mean | group B mean | t | raw p | holm p | Cohen's d | significant |
|---|---:|---:|---:|---:|---:|---:|---|
| own_effect_symbol_0 | 0.0501 | 0.0035 | 49.703 | 0.0000 | 0.0000 | 18.786 | True |
| own_effect_symbol_1 | 0.0498 | 0.0031 | 43.339 | 0.0000 | 0.0000 | 16.381 | True |
| two_symbol_vs_single_symbol | 0.0501 | 0.1099 | -62.940 | 0.0000 | 0.0000 | -23.789 | True |
| symmetry_check_symbol0_vs_symbol1 | 0.0501 | 0.0498 | 0.337 | 0.7386 | 0.7386 | 0.127 | False |

## Verdict
Own-effect replication, symbol 0 (decorrelate_0 > naive_0, corrected): True.
Own-effect replication, symbol 1 (decorrelate_1 > naive_1, corrected): True.
Two-symbol vs. single-symbol magnitude differs (corrected): True. Two-symbol decorrelate_0 mean=0.0501 vs. single-symbol linear_raw v=0.95 decorrelate mean=0.1099, Cohen's d=-23.789.
Symmetry check (symbol 0 vs. symbol 1 decorrelate effect, corrected): different=False (expected: False).
