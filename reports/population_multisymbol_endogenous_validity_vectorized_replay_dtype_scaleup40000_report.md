# Reduced-Precision Replay Buffer Storage at Scale: N=40,000 (item 15), multi-symbol

## Pre-registration
Design and both reading rules were written and committed in docs/symbolic_stabilization_population_vectorized_replay_dtype_scaleup.md before this data was collected.

Population size: 40000 agents/run. Storage: float16 (state/reward/done), int8 (action). Independent runs: 15 (seed_base = 100,000,000 + run_index*100).

## Primary: mean-field consistency check (descriptive)

New mean final-acquisition-round validity (target symbol): 0.162905 (SD=0.000064, n=15).
P2's own mean (N=20, sequential): 0.162097 -- relative error 0.4985%.
P5's own mean (N=100, sequential): 0.163149 -- relative error 0.1495%.
**Mean consistent with mean-field convergence (both within 10%): True**

## Secondary (pre-registered): variance-scaling F-test vs. P5's own N=100 variance

P5's own variance: 0.00000380 (SD=0.00195, n=15). This run's variance: 0.00000000 (SD=0.000064, n=15). Predicted ratio (1/N scaling, 100/40000): 0.002500. Observed ratio: 0.001069.
F-statistic: 0.427596. Two-sided p-value: 0.123768.
**Variance consistent with 1/N scaling (p>=0.05): True**

## Verdict
Mean-field consistency: CONSISTENT.
Variance-scaling consistency: CONSISTENT.
