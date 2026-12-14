# Vectorized Population Simulation: Validation Against P1 (item 15)

## Process note
The design document (docs/symbolic_stabilization_population_vectorized_validation.md) was written and committed AFTER this run, not before -- a disclosed violation of this project's usual pre-register-before-data-collection discipline. The pass/fail threshold (10% relative error) was fixed in this script's own code before run() was called, but was not externalized into a separately-committed file first. See that document's own opening section for the full disclosure.

Population size: 20 agents/run (matches P1 exactly). Independent runs: 15 (fresh, disjoint seeds, seed_base = 90,000,000 + run_index*100). Implementation: agents/dqn_agent_batched.py::BatchedDQNAgent + env/cue_validity_env_batched.py::BatchedCueValidityEnv, vs. P1's/P4's sequential agents/dqn_agent.py::DQNAgent + env/cue_validity_env.py::CueValidityEnv.

## Result

New mean final-acquisition-round validity: 0.340112 (SD=0.012916, n=15).
P1's published mean (20 agents, sequential implementation): 0.34 (SD=0.009189, recomputed from P1's own committed trajectory checkpoint; P1's own report states only the mean).
P4's published mean (100 agents, sequential implementation): 0.3401.
Relative error vs. P1 mean: 0.0331%.
Relative error vs. P4 mean: 0.0037%.
SD ratio (this run's SD / P1's own SD): 1.4056 -- descriptive only, not part of the pre-registered pass/fail criterion.

## Verdict: VALIDATED
The batched implementation reproduces the sequential implementation's published equilibrium within the pre-registered 10% relative-error tolerance.
