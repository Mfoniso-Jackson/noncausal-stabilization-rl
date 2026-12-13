# Population-Scale Equilibrium-Validity Dose-Response, 25x Population-Size Scale-Up (P6)

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_population_scaleup500_equilibrium_validity_dose_response.md before this data was collected. All data below is freshly collected (500 agents/run, fully disjoint seeds); none of it reuses P1-P5's own already-published runs, except P5's checkpoint, read directly (not re-collected) for the variance-scaling comparison.

## Primary analysis: consecutive-pair dose-response (Holm-corrected family of 3)

| pair | mean A | mean B | t | p | Cohen's d | holm p | declines | survives correction |
|---|---:|---:|---:|---:|---:|---:|---|---|
| none_vs_padded | 0.3425 | 0.2906 | 115.042 | 0.0000 | 43.481 | 0.0000 | True | True |
| padded_vs_half | 0.2906 | 0.2296 | 118.804 | 0.0000 | 44.903 | 0.0000 | True | True |
| half_vs_real | 0.2296 | 0.1633 | 139.673 | 0.0000 | 52.791 | 0.0000 | True | True |

**Verdict: MONOTONIC DOSE-RESPONSE**.

## Secondary analysis (pre-registered): variance-scaling F-test vs. P5's published N=100 data (Holm-corrected family of 4)

| condition | Var(N=100) | Var(N=500) | observed ratio | predicted ratio (1/N) | F | p | holm p | rejects 1/N scaling |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| none | 0.000022 | 0.000002 | 0.0922 | 0.2000 | 0.461 | 0.1594 | 0.6377 | False |
| padded | 0.000009 | 0.000001 | 0.1119 | 0.2000 | 0.560 | 0.2894 | 0.8683 | False |
| half | 0.000020 | 0.000003 | 0.1433 | 0.2000 | 0.716 | 0.5406 | 0.8683 | False |
| real | 0.000004 | 0.000000 | 0.1255 | 0.2000 | 0.628 | 0.3941 | 0.8683 | False |

**Scaling verdict: CONSISTENT WITH 1/N SCALING**.

## Secondary: replication check against P3's own 20-agent published means (descriptive, not formally tested)

| condition | P3 published mean (20 agents) | new mean (500 agents, 15 fresh runs) | difference |
|---|---:|---:|---:|
| none | 0.34 | 0.3425 | +0.0025 |
| padded | 0.292 | 0.2906 | -0.0014 |
| real | 0.162 | 0.1633 | +0.0013 |

## Secondary: stability (round 60 vs. round 55) and spread

| condition | mean |round60-round55| | min final | mean final | max final |
|---|---:|---:|---:|---:|
| none | 0.0163 | 0.3401 | 0.3425 | 0.3449 |
| padded | 0.0126 | 0.2886 | 0.2906 | 0.2923 |
| half | 0.0056 | 0.2267 | 0.2296 | 0.2318 |
| real | 0.0022 | 0.1621 | 0.1633 | 0.1644 |
