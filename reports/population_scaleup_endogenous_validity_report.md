# Population-Scale Endogenous Validity: 5x Population-Size Scale-Up (P4)

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_population_scaleup_endogenous_validity.md before any of the data below was collected.

Population size: 100 agents/run (P1's 20 x 5). Independent runs per arm: 15. Acquisition: 60 rounds x 50 episodes/agent (3000 episodes/agent). Post-intervention: 30 rounds x 50 episodes/agent (1500 episodes/agent).

## Primary test

| test | group A mean (interacting/control) | group B mean | t | p | Cohen's d | significant |
|---|---:|---:|---:|---:|---:|---|
| P4_interacting_vs_control | 0.037524 | 0.037567 | -0.2463 | 0.807247 | -0.0931 | False |

## Secondary (uncorrected manipulation checks)

| test | group A mean | group B mean | t | p | Cohen's d | significant |
|---|---:|---:|---:|---:|---:|---|
| P4a_interacting_vs_floor | 0.037524 | 0.007601 | 153.4555 | 0.0 | 57.9996 | True |
| P4b_control_vs_floor | 0.037567 | 0.007601 | 184.2999 | 0.0 | 69.6572 | True |

## Descriptive: realized final-acquisition-round validity across the 15 interacting runs

min=0.3308, mean=0.3401, max=0.3476. P1's published mean at population_size=20: 0.3400 (difference: +0.0001).

## Verdict
P4 significant: False.
P4a (interacting vs floor) significant: True.
P4b (control vs floor) significant: True.
