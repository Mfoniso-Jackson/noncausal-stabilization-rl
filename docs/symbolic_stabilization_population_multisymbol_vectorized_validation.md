# Validating the Batched Implementation Against P2 (Multi-Symbol, N=20)

Written and committed before any data for this specific run is
collected -- correcting the disclosed process lapse from the
single-symbol validation run
(`docs/symbolic_stabilization_population_vectorized_validation.md`),
where the script was written and run before this kind of document was
committed.

## Why this experiment

Mission playbook item 15's batched rewrite
(`agents/dqn_agent_batched.py::BatchedDQNAgent`,
`env/cue_validity_env_batched.py::BatchedCueValidityEnv`) is validated
only for the single-symbol lineage (P1, at N=20 and N=10,000). The
multi-symbol population lineage (P2/P3/P5/P6) has no batched
counterpart yet. A new environment class,
`env/multi_symbol_cue_validity_env_batched.py::BatchedMultiSymbolCueValidityEnv`,
generalizes `BatchedCueValidityEnv` to N independently-interveneable
symbols, mirroring the scalar
`env/multi_symbol_cue_validity_env.py::MultiSymbolCueValidityEnv`.
`BatchedDQNAgent` itself needs no changes: `MultiSymbolLinearAgentWrapper`
(`experiments/symbolic_stabilization_identity_experiment.py`) already
passes `feature_dim`/`action_count` straight through to the sequential
`DQNAgent` with no single-cue-specific assumption, and
`BatchedDQNAgent`'s own `state_size`/`action_size` are equally generic.

Unit tests for the new environment class
(`tests/multi_symbol_cue_validity_env_batched_test.py`, 10 tests) and a
direct training smoke test (20 agents, 2 symbols at validity 0.95,
3000 episodes, mean proxy_dependence for the target symbol came back
clearly positive at 0.087 -- lower than the single-symbol case's own
0.164 at comparable settings, consistent with capacity being shared
between two valid symbols rather than a bug) already passed before
this document was written. This document pre-registers the actual
validation run: reproducing P2's own published 20-agent,
2-symbol equilibrium exactly, following the same non-negotiable
validation gate this project applied to the single-symbol batched
implementation.

## Design

Reproduces `experiments/population_multisymbol_endogenous_validity_experiment.py`'s
`interacting_n2_real` arm exactly, with the batched implementation in
place of the sequential one. Same endogenous-validity feedback loop as
P1/the single-symbol validation run, but with
`BatchedMultiSymbolCueValidityEnv` instead of
`BatchedCueValidityEnv`: two symbols (`TARGET_SYMBOL=0`,
`COMPANION_SYMBOL=1`), the companion held fixed at `V_CEIL=0.95`
throughout (matching P2's `interacting_n2_real` arm precisely), and
the target symbol's validity driven round-by-round by the population's
own mean proxy-dependence on the target symbol specifically (the same
feedback rule as P1/P2, applied to symbol 0 only).

- `POPULATION_SIZE = 20`
- `NUM_RUNS = 15`
- `BLOCK_SIZE = 50`, `ACQUISITION_ROUNDS = 60`
- `V_FLOOR = 0.1`, `V_CEIL = 0.95`, `K_GAIN = 5.0`
- `EPSILON_START = 1.0`, `EPSILON_END = 0.04`
- Agent hyperparameters identical to the single-symbol validation run
  and to P2's own: `lr=0.015`, `gamma=0.95`, `replay_size=8000`,
  `batch_size=32`, `target_update=50`, `train_frequency=4`.
- `seed_base = 91,000,000 + run_index*100` (a fresh seed range,
  distinct from every other experiment in this project).
- Acquisition only (no post-decorrelation intervention phase) -- this
  validates the feedback loop itself, exactly as the single-symbol
  validation run did for P1, not the full P2 decorrelate-intervention
  design.

## Pre-registered analysis and pass/fail criterion

**Primary**: mean final-acquisition-round validity (target symbol)
across the 15 runs, compared against P2's own published
`interacting_n2_real` value, recomputed directly from P2's own
committed trajectory checkpoint
(`results/population_multisymbol_endogenous_validity_trajectories_checkpoint.csv`):
mean 0.162097, SD 0.003138, n=15.

**Validated** if the relative error between this run's mean and
0.162097 is `<= 10%` -- the identical tolerance and identical
one-value target-metric comparison used for the single-symbol
validation gate (which passed at 0.03% relative error against P1's
0.340).

**Descriptive only, not part of the pass/fail criterion**: the ratio
of this run's SD to P2's own SD (0.003138), reported for completeness,
exactly as the single-symbol validation run reported its own SD ratio
against P1's (1.4056) without it affecting the verdict -- consistent
with the one acknowledged, deliberate numerical difference between
`BatchedDQNAgent` and the sequential `DQNAgent` (synchronized vs.
sequential-within-batch gradient application, documented in
`BatchedDQNAgent`'s own docstring).

## What this does and does not establish

A pass here validates the multi-symbol batched implementation at the
one population size (20) this project has already published for the
multi-symbol lineage -- it does not by itself license any new
population size. As with the single-symbol lineage, a validated
implementation would then need its own further run(s) at a genuinely
larger population size to demonstrate any payoff, which is a separate,
later decision.

A fail would mean the new environment class or its interaction with
`BatchedDQNAgent` has a bug not caught by the unit tests or the smoke
test above, and the implementation should not be trusted for any
multi-symbol population size until fixed and re-validated.
