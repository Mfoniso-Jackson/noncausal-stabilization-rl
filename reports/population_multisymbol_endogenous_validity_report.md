# Population-Scale Multi-Symbol Endogenous Validity (P2)

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_population_multisymbol_endogenous_validity.md before any of the new data below was collected. N=1 interacting/control cells are reused directly from P1 (results/population_endogenous_validity_checkpoint.csv).

## Primary test

P2_DiD: diff_interacting(N1-N2_real)=0.030568, diff_control(N1-N2_real)=0.030657, z=0.1833, p=0.854562, significant=False

## Secondary (uncorrected)

| test | detail | stat | p | Cohen's d | significant |
|---|---|---:|---:|---:|---|
| P2_direct_interacting_vs_control_n2_real | 0.007204 vs 0.007334 | -0.8349 | 0.410822 | -0.3156 | False |
| P2a_real_vs_padded_interacting | 0.007204 vs 0.029784 | -65.0747 | 0.0 | -24.5956 | True |
| P2b_padded_vs_n1_interacting | 0.029784 vs 0.037772 | -17.0673 | 0.0 | -6.4508 | True |
| P2c_interacting_real_vs_floor | 0.007204 vs 0.006894 | 1.344 | 0.189743 | 0.508 | False |
| P2d_control_real_vs_floor | 0.007334 vs 0.006894 | 1.8568 | 0.073893 | 0.7018 | False |
| P2e_interacting_padded_vs_floor | 0.029784 vs 0.006894 | 58.6858 | 0.0 | 22.1809 | True |

## Population-level retention ratios (descriptive)
ratio_interacting (n2_real/N1) = 0.1907
ratio_control (n2_real/N1) = 0.1931

## Realized final-acquisition-round validity spread (descriptive)
real companion: min=0.1537, mean=0.1621, max=0.1683
padded companion: min=0.2764, mean=0.2920, max=0.3071

## Verdict
P2_DiD significant: False.
