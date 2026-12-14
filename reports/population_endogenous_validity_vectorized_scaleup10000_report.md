# Vectorized Population Simulation at Scale: N=10,000 (item 15 continuation)

## Pre-registration
Design and both reading rules were written and committed in docs/symbolic_stabilization_population_vectorized_scaleup10000.md before this data was collected.

Population size: 10000 agents/run. Independent runs: 15 (fresh, disjoint seeds, seed_base = 95,000,000 + run_index*100). Implementation: agents/dqn_agent_batched.py::BatchedDQNAgent + env/cue_validity_env_batched.py::BatchedCueValidityEnv (already validated against P1 at N=20).

## Primary: mean-field consistency check (descriptive, not a significance test against a null)

New mean final-acquisition-round validity: 0.340323 (SD=0.000496, n=15).
P1's own mean (N=20, sequential): 0.340249 -- relative error 0.0217%.
P4's own mean (N=100, sequential): 0.340121 -- relative error 0.0593%.
**Mean consistent with mean-field convergence (both within 10%): True**

## Secondary (pre-registered): variance-scaling F-test vs. P4's own N=100 variance

P4's own variance: 0.00002122 (SD=0.004607, n=15). This run's variance: 0.00000025 (SD=0.000496, n=15). Predicted ratio (1/N scaling, 100/10000): 0.010000. Observed ratio: 0.011591.
F-statistic: 1.159138. Two-sided p-value: 0.786182.
**Variance consistent with 1/N scaling (p>=0.05): True**

## Verdict
Mean-field consistency: CONSISTENT.
Variance-scaling consistency: CONSISTENT.
