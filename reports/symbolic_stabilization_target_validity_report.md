# Symbolic Stabilization: Does the Target Symbol's Own Validity Change Interference Magnitude? Testing S19

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_target_validity_architecture.md before any of the data below was collected. N=1 at both validities, and N=2 at validity 0.95, are reused from already-committed results; only N=2 at validity 0.5 is new data.

## Primary family (Holm-corrected)

| test | group A mean | group B mean | stat | raw p | holm p | Cohen's d | significant |
|---|---:|---:|---:|---:|---:|---:|---|
| N2_v0.5_own_effect | 0.0214 | 0.0035 | 19.040 | 0.0000 | 0.0000 | 7.196 | True |
| S19_DiD_v0.5_vs_v0.95 | 0.0406 | 0.0598 | 14.074 | 0.0000 | 0.0000 | -- | True |

## Secondary (uncorrected)

| test | group A mean | group B mean | stat | raw p | Cohen's d |
|---|---:|---:|---:|---:|---:|
| N2_naive_baseline_sanity_check | 0.0035 | 0.0035 | 0.000 | 1.0000 | 0.000 |

## Dose-response-by-target-validity summary (descriptive)

| target validity | N1 | N2 | retention ratio |
|---:|---:|---:|---:|
| 0.5 | 0.0619 | 0.0214 | 0.3449 |
| 0.95 | 0.1099 | 0.0501 | 0.4557 |

## Verdict
N=2 own-effect significant at target validity 0.5: True.
S19_DiD significant (absolute drop differs by target validity): True.
Reading: S19 supported: the absolute N1-to-N2 drop differs between target validity 0.5 and 0.95 (retention ratios 0.345 vs 0.456).
