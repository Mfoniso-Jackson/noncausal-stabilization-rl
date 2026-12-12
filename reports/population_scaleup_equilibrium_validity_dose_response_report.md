# Population-Scale Equilibrium-Validity Dose-Response, 5x Population-Size Scale-Up (P5)

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_population_scaleup_equilibrium_validity_dose_response.md before this data was collected. All data below is freshly collected (100 agents/run, fully disjoint seeds); none of it reuses P1-P4's own already-published runs.

## Primary analysis: consecutive-pair dose-response (Holm-corrected family of 3)

| pair | mean A | mean B | t | p | Cohen's d | holm p | declines | survives correction |
|---|---:|---:|---:|---:|---:|---:|---|---|
| none_vs_padded | 0.3412 | 0.2910 | 34.835 | 0.0000 | 13.166 | 0.0000 | True | True |
| padded_vs_half | 0.2910 | 0.2307 | 42.858 | 0.0000 | 16.199 | 0.0000 | True | True |
| half_vs_real | 0.2307 | 0.1631 | 53.335 | 0.0000 | 20.159 | 0.0000 | True | True |

**Verdict: MONOTONIC DOSE-RESPONSE**.

**Scale-invariance reading: SCALE-INVARIANT (matches P3's own verdict)**.

## Secondary: replication check against P3's own 20-agent published means (descriptive, not formally tested)

| condition | P3 published mean (20 agents) | new mean (100 agents, 15 fresh runs) | difference |
|---|---:|---:|---:|
| none | 0.34 | 0.3412 | +0.0012 |
| padded | 0.292 | 0.2910 | -0.0010 |
| real | 0.162 | 0.1631 | +0.0011 |

## Secondary: stability (round 60 vs. round 55) and spread

| condition | mean |round60-round55| | min final | mean final | max final |
|---|---:|---:|---:|---:|
| none | 0.0163 | 0.3302 | 0.3412 | 0.3507 |
| padded | 0.0129 | 0.2839 | 0.2910 | 0.2952 |
| half | 0.0060 | 0.2240 | 0.2307 | 0.2387 |
| real | 0.0021 | 0.1594 | 0.1631 | 0.1671 |
