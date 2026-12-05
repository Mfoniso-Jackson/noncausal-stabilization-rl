# Symbolic Stabilization: Does the Long-Run Extinction Result Extend to Interference, and to the Full-Extinction Architecture?

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_long_run_interference.md before any of the data below was collected. Both conditions extend the post-intervention budget to 15,000 episodes (10x the standard 1,500). Holm-Bonferroni correction applied across the 2-test family.

## Results

| test | group A mean (decorrelate) | group B mean (naive) | t | raw p | holm p | Cohen's d | significant |
|---|---:|---:|---:|---:|---:|---:|---|
| long_run_interference_linear | 0.0045 | 0.0036 | 1.704 | 0.0995 | 0.1990 | 0.644 | False |
| long_run_floor_neural | 0.0024 | 0.0022 | 0.222 | 0.8262 | 0.8262 | 0.084 | False |

Extinction half-life still censored (never reached half of acquisition-end CDS within 300 blocks / 15,000 episodes) for 15/15 seeds (linear, N=2) and 15/15 seeds (neural, N=2).

## Verdict
Condition A -- interference-suppressed effect fully resolves at episode 15,000 (decorrelate indistinguishable from naive): True.
Condition B -- 'already at the floor' remains the final word at episode 15,000 (decorrelate indistinguishable from naive): True.
