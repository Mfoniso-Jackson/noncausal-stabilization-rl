# Vectorized Multi-Symbol Population Simulation at Scale: N=10,000 (item 15 continuation)

## Pre-registration
Design and both reading rules were written and committed in docs/symbolic_stabilization_population_multisymbol_vectorized_scaleup10000.md before this data was collected.

Population size: 10000 agents/run. Independent runs: 15 (fresh, disjoint seeds, seed_base = 96,000,000 + run_index*100). Implementation: agents/dqn_agent_batched.py::BatchedDQNAgent + env/multi_symbol_cue_validity_env_batched.py::BatchedMultiSymbolCueValidityEnv (already validated against P2 at N=20).

## Primary: mean-field consistency check (descriptive, not a significance test against a null)

New mean final-acquisition-round validity (target symbol): 0.162881 (SD=0.000195, n=15).
P2's own mean (N=20, sequential): 0.162097 -- relative error 0.4834%.
P5's own mean (N=100, sequential): 0.163149 -- relative error 0.1645%.
**Mean consistent with mean-field convergence (both within 10%): True**

## Secondary (pre-registered): variance-scaling F-test vs. P5's own N=100 variance

P5's own variance: 0.00000380 (SD=0.00195, n=15). This run's variance: 0.00000004 (SD=0.000195, n=15). Predicted ratio (1/N scaling, 100/10000): 0.010000. Observed ratio: 0.010005.
F-statistic: 1.000525. Two-sided p-value: 0.999230.
**Variance consistent with 1/N scaling (p>=0.05): True**

## Verdict
Mean-field consistency: CONSISTENT.
Variance-scaling consistency: CONSISTENT.
