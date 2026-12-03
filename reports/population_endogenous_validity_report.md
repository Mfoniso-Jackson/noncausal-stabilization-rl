# Population-Scale Endogenous Validity: Minimal Interacting-Population Pilot (P1)

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_population_endogenous_validity.md before any of the data below was collected.

Population size: 20 agents/run. Independent runs per arm: 15. Acquisition: 60 rounds x 50 episodes/agent (3000 episodes/agent). Post-intervention: 30 rounds x 50 episodes/agent (1500 episodes/agent).

## Primary test

| test | group A mean (interacting/control) | group B mean | t | p | Cohen's d | significant |
|---|---:|---:|---:|---:|---:|---|
| P1_interacting_vs_control | 0.037772 | 0.037991 | -0.4802 | 0.634803 | -0.1815 | False |

## Secondary (uncorrected manipulation checks)

| test | group A mean | group B mean | t | p | Cohen's d | significant |
|---|---:|---:|---:|---:|---:|---|
| P1a_interacting_vs_floor | 0.037772 | 0.007725 | 63.3129 | 0.0 | 23.9298 | True |
| P1b_control_vs_floor | 0.037991 | 0.007725 | 65.5013 | 0.0 | 24.757 | True |

## Descriptive: realized final-acquisition-round validity across the 15 interacting runs

min=0.3250, mean=0.3402, max=0.3546

## Verdict
P1 significant: False.
P1a (interacting vs floor) significant: True.
P1b (control vs floor) significant: True.
