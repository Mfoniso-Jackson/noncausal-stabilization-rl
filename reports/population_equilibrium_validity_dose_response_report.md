# Population-Scale Equilibrium-Validity Dose-Response (P3)

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_population_equilibrium_validity_dose_response.md before this data was collected. All data below is freshly collected (new seeds); none of it reuses P1/P2's own already-published runs.

## Primary analysis: consecutive-pair dose-response (Holm-corrected family of 3)

| pair | mean A | mean B | t | p | Cohen's d | holm p | declines | survives correction |
|---|---:|---:|---:|---:|---:|---:|---|---|
| none_vs_padded | 0.3389 | 0.2922 | 13.397 | 0.0000 | 5.064 | 0.0000 | True | True |
| padded_vs_half | 0.2922 | 0.2305 | 21.988 | 0.0000 | 8.311 | 0.0000 | True | True |
| half_vs_real | 0.2305 | 0.1636 | 34.026 | 0.0000 | 12.861 | 0.0000 | True | True |

**Verdict: MONOTONIC DOSE-RESPONSE**.

## Secondary: replication check against P1/P2's already-published means (descriptive, not formally tested)

| condition | published mean | new mean (15 fresh runs) | difference |
|---|---:|---:|---:|
| none | 0.34 | 0.3389 | -0.0011 |
| padded | 0.292 | 0.2922 | +0.0002 |
| real | 0.162 | 0.1636 | +0.0016 |

## Secondary: stability (round 60 vs. round 55) and spread

| condition | mean |round60-round55| | min final | mean final | max final |
|---|---:|---:|---:|---:|
| none | 0.0159 | 0.3168 | 0.3389 | 0.3509 |
| padded | 0.0124 | 0.2762 | 0.2922 | 0.3149 |
| half | 0.0058 | 0.2210 | 0.2305 | 0.2443 |
| real | 0.0025 | 0.1547 | 0.1636 | 0.1699 |
