# Symbolic Stabilization: Does Uncertainty Modulate the Interference Effect?

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_uncertainty_interference_interaction.md before any of the data below was collected. Only the N=2, noise=0.6 cell is new data; the other three cells (N=1 noise=0, N=1 noise=0.6, N=2 noise=0) are already-committed results. Holm-Bonferroni correction applied across the 2-test primary family; the own-effect manipulation check is reported uncorrected.

## Four-cell summary

| N | noise=0.0 | noise=0.6 |
|---:|---:|---:|
| 1 | 0.1099 | 0.0393 |
| 2 | 0.0501 | 0.0200 |

## Results

| test | group A mean | group B mean | stat | raw p | holm p | Cohen's d | significant |
|---|---:|---:|---:|---:|---:|---:|---|
| N2_vs_N1_at_noise06 | 0.0200 | 0.0393 | 16.372 | 0.0000 | 0.0000 | 6.188 | True |
| difference_in_differences | 0.0192 | 0.0598 | -26.848 | 0.0000 | 0.0000 | n/a | True |
| own_effect_manipulation_check (uncorrected) | 0.0200 | 0.0025 | 19.798 | 0.0000 | n/a | 7.483 | n/a |

## Verdict
Interference (N1-to-N2 drop) present at noise=0.6: True.
Interference magnitude at noise=0.0: 0.0598. At noise=0.6: 0.0192.
Interference magnitude differs between noise levels (difference-in-differences, corrected): True.
