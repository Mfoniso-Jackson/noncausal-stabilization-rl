# Symbolic Stabilization: Does the Optimizer/Update-Rule Drive Interference Severity? Pre-Registration

Written and committed before any results from this experiment exist.
Direct continuation of `docs/symbolic_stabilization_hidden_depth_architecture.md`,
which ruled out hidden-layer depth as the driver of `linear_raw`'s
uniquely high (~46%) N1-to-N2 retention ratio against every other
tested architecture's ~17-26%, leaving the optimizer and its
hyperparameters as the one thing that still differs between
`linear_raw` (`agents/dqn_agent.py::DQNAgent`, a hand-written SGD-style
delta rule) and every Adam-based agent in this line (including that
experiment's own `hidden_layers=0` condition, architecturally a bare
linear model like `linear_raw` itself, but trained with Adam,
`lr=1e-3`, `target_update=200` rather than `linear_raw`'s `lr=0.015`,
`target_update=50`).

## What this tests (S12)

Two things remain confounded between `linear_raw` and the previous
experiment's `hidden_layers=0` condition: the optimizer **algorithm**
(a hand-written delta rule vs. Adam) and the specific **hyperparameter
values** (`lr=0.015`/`target_update=50` vs. `lr=1e-3`/`target_update=200`).
This experiment adds one new condition -- a bare linear model (identical
architecture to `hidden_layers=0`) trained with **Adam using
`linear_raw`'s own exact hyperparameter values** (`lr=0.015`,
`target_update=50`, `gamma=0.95`, `replay_size=8000`, `batch_size=32`,
`train_frequency=4`) -- to separate these two factors:

- If this new condition's retention ratio resembles `linear_raw`'s
  (~46%), the hyperparameter *values* are the driver, and optimizer
  algorithm identity is incidental.
- If it instead resembles `hidden_layers=0`'s (~17%), the optimizer
  **algorithm** itself (Adam's adaptive per-parameter updates and
  momentum vs. a simple, uniform-step delta rule) is the driver,
  independent of hyperparameter values.
- A result between the two, or not cleanly matching either, is reported
  as such rather than forced into one reading.

## Design

- Environment: `MultiSymbolCueValidityEnv`, `cue_validities=[0.95]` (N=1)
  and `cue_validities=[0.95, 0.95]` (N=2), identical to every
  architecture-generalization experiment in this line.
- Agent: a new `LinearAdamMatchedAgentWrapper` -- architecturally
  identical to `hidden_layers=0` from the previous experiment (a bare
  `Linear(feature_dim, action_count)`, no nonlinearity, trained via
  Adam with replay and a target network), but with every hyperparameter
  set to `linear_raw`'s own exact values rather than `neural_raw`'s:
  `lr=0.015`, `gamma=0.95`, `replay_size=8000`, `batch_size=32`,
  `target_update=50`, `train_frequency=4`. The flat input representation
  (`env.observation_vector()`) and the exact-probe metric methodology
  are reused unchanged.
- 15 seeds, same episode budget (3000 acquisition, 1500 intervention) as
  every condition in this line.
- N=1: single `decorrelate`/`naive` pair. N=2: `decorrelate_0`/`naive_0`.

## Metrics

`proxy_dependence`, via the same exact-probe method used throughout this
line.

## Success / failure criteria (fixed before data collection)

**Primary family (Holm-Bonferroni corrected together, 2 tests):**

1. **DiD vs. `hidden_layers=0`** (same manual difference-in-differences
   methodology already used in
   `docs/symbolic_stabilization_hidden_depth_architecture.md` and
   `docs/symbolic_stabilization_uncertainty_interference_interaction.md`):
   is this new condition's absolute N1-to-N2 drop different from
   `hidden_layers=0`'s (reused from already-committed data)? A
   significant difference, with this condition's drop smaller
   (proportionally closer to `linear_raw`'s pattern), would suggest
   hyperparameter values matter.
2. **DiD vs. `linear_raw`**: is this new condition's absolute N1-to-N2
   drop different from `linear_raw`'s own (reused from already-committed
   `docs/symbolic_stabilization_identity_experiment.md` data, N=1:
   0.1099, N=2: 0.0501)? A non-significant difference here, combined
   with a significant difference in test 1, would indicate this new
   condition behaves like `linear_raw` once hyperparameters are matched
   -- supporting the hyperparameter-values explanation over the
   optimizer-algorithm one.

**Secondary, uncorrected checks:**

3. N=2 naive-baseline sanity check (is the naive baseline comparable to
   other architectures' clean N=2 baselines, not inflated the way the
   attention architecture's was?).
4. N=1 own-effect (continuity/manipulation check; no prior published
   value for this specific condition).
5. N=2 own-effect (`decorrelate_0` vs. `naive_0`).
6. Interference within this condition (N=2 vs. N=1).
7. The retention ratio itself, reported descriptively alongside
   `linear_raw`'s (0.456), `hidden_layers=0`'s (0.167),
   `hidden_layers=1`'s (0.224), and `hidden_layers=2`/`neural_raw`'s
   (0.199), for the full comparative picture.

## What would change this plan after the fact

Nothing above will change after results are inspected, following the
same discipline as every prior pre-registration in this project.

## Implementation note on run reliability

Following the precedent established by every architecture-generalization
experiment in this line, the runner script checkpoints each seed's
results to disk immediately on completion and resumes from the last
completed seed on restart.
