# Reduced-Precision Replay Buffer Storage at Scale: N=40,000 (item 15)

## Pre-registration
Design and both reading rules were written and committed in docs/symbolic_stabilization_population_vectorized_replay_dtype_scaleup.md before this data was collected.

Population size: 40000 agents/run. Storage: float16 (state/reward/done), int8 (action). Independent runs: 15 (seed_base = 99,000,000 + run_index*100).

## Primary: mean-field consistency check (descriptive)

New mean final-acquisition-round validity: 0.340316 (SD=0.000253, n=15).
P1's own mean (N=20, sequential): 0.340249 -- relative error 0.0197%.
P4's own mean (N=100, sequential): 0.340121 -- relative error 0.0573%.
**Mean consistent with mean-field convergence (both within 10%): True**

## Secondary (pre-registered): variance-scaling F-test vs. P4's own N=100 variance

P4's own variance: 0.00002122 (SD=0.004607, n=15). This run's variance: 0.00000006 (SD=0.000253, n=15). Predicted ratio (1/N scaling, 100/40000): 0.002500. Observed ratio: 0.003013.
F-statistic: 1.205344. Two-sided p-value: 0.731611.
**Variance consistent with 1/N scaling (p>=0.05): True**

## Verdict
Mean-field consistency: CONSISTENT.
Variance-scaling consistency: CONSISTENT.
