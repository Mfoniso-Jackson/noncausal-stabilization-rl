# Symbolic Stabilization: Does Hidden-Layer Depth Drive Interference Severity? Pre-Registration

Written and committed before any results from this experiment exist.
Direct continuation of the cross-architecture synthesis in
`docs/symbolic_stabilization_experts_architecture.md`: across the four
architectures tested so far, every one with a nonlinear hidden layer
(`neural_raw`, `recurrent_gru`, the independent-experts architecture)
retains ~20-26% of its single-symbol effect at N=2, while the one
architecture with no hidden layer at all (`linear_raw`) retains ~46%,
roughly double. That comparison is suggestive but confounded:
`linear_raw` (`agents/dqn_agent.py::DQNAgent`) differs from `neural_raw`
in far more than hidden-layer depth -- a different optimizer (a
hand-written SGD-style delta rule vs. Adam), a different learning rate
(0.015 vs. 0.001), and different replay/batch/target-update settings.
This experiment isolates hidden-layer depth as the *only* varying
factor, holding every other hyperparameter, the optimizer, and the flat
input representation fixed at `neural_raw`'s own established values.

## What this tests (S11)

Does the severity of capacity-sharing interference (how much of a
single-symbol effect survives at N=2, both in absolute terms and as a
fraction of the N=1 baseline) increase with the number of nonlinear
hidden layers in an otherwise-identical architecture?

## Design

- Environment: `MultiSymbolCueValidityEnv`, `cue_validities=[0.95]` (N=1)
  and `cue_validities=[0.95, 0.95]` (N=2), identical to every
  architecture-generalization experiment in this line.
- Agent: a new `MLPDepthAgentWrapper(hidden_layers)`, using the **flat**
  input representation (`env.observation_vector()`, the full
  concatenated feature vector), not the per-symbol tokenization used by
  the attention/experts line -- this experiment holds representation
  fixed and varies only depth, a deliberately orthogonal axis to that
  earlier line.
  - `hidden_layers=0`: a single `Linear(feature_dim, action_count)`,
    no nonlinearity at all -- the direct linear case, but trained with
    `neural_raw`'s own Adam/replay/target-network machinery rather than
    `linear_raw`'s different hand-written update rule, so depth is
    isolated from optimizer differences.
  - `hidden_layers=1`: `Linear(feature_dim, 32)` + ReLU +
    `Linear(32, action_count)`.
  - `hidden_layers=2`: `Linear(feature_dim, 32)` + ReLU +
    `Linear(32, 32)` + ReLU + `Linear(32, action_count)`. **This is
    architecturally identical to `neural_raw`'s established `MLPQNet`**
    (`experiments/symbolic_stabilization_neural_architecture_experiment.py`),
    same hyperparameters throughout. Rather than rerun it, this
    experiment reuses its already-committed N=1 and N=2 results
    (`results/symbolic_stabilization_neural_architecture_n1_summaries.csv`,
    `..._n2_summaries.csv`) directly as the `hidden_layers=2` data
    point, stating the architectural equivalence explicitly here rather
    than simply asserting it.
  Every hyperparameter matched to `neural_raw` exactly regardless of
  depth: `lr=1e-3` (Adam), `gamma=0.95`, `replay_size=8000`,
  `batch_size=32`, `target_update=200`, `train_every_steps=4`, hidden
  size 32 (for any hidden layer present).
- 15 seeds, same episode budget (3000 acquisition, 1500 intervention) as
  every condition in this line. Only `hidden_layers=0` and
  `hidden_layers=1` require new data collection (`hidden_layers=2` is
  reused).

## Metrics

`proxy_dependence`, via the same exact-probe method used throughout this
line (`read_metrics_for_symbol`, reused by import from
`experiments/symbolic_stabilization_neural_architecture_experiment.py`
unchanged, since it already operates on the flat feature vector this
experiment also uses).

## Success / failure criteria (fixed before data collection)

**Primary family (Holm-Bonferroni corrected together, 3 tests):**

1. **`hidden_layers=0` N=2 own-effect**: `decorrelate_0` vs. `naive_0`,
   `compare_groups`, p < 0.05, decorrelate magnitude greater than naive.
2. **`hidden_layers=1` N=2 own-effect**: same comparison.
3. **The key test for S11**: a difference-in-differences test (the same
   manual two-independent-differences z-test methodology already used in
   `docs/symbolic_stabilization_uncertainty_interference_interaction.md`,
   extended here rather than introduced fresh) comparing the *absolute*
   N1-to-N2 drop (`mean(N1 decorrelate) - mean(N2 decorrelate)`) between
   `hidden_layers=0` and `hidden_layers=2` (reused). S11 predicts this
   difference is significant and in the direction of `hidden_layers=2`
   showing a *larger* absolute drop (more severe interference) than
   `hidden_layers=0`.

**Secondary, uncorrected checks (reported for completeness and to assess
monotonicity across the full depth range, not treated as confirmatory
hypothesis tests):**

4. `hidden_layers=0` N=1 own-effect (continuity/manipulation check).
5. `hidden_layers=1` N=1 own-effect (continuity/manipulation check).
6. `hidden_layers=0` interference (is N=2 significantly smaller than
   N=1, within this depth alone?).
7. `hidden_layers=1` interference (same, within this depth).
8. Exploratory difference-in-differences: `hidden_layers=0` vs.
   `hidden_layers=1` (checks the first step of the depth sweep).
9. Exploratory difference-in-differences: `hidden_layers=1` vs.
   `hidden_layers=2` (reused) (checks the second step).
10. The full three-point retention-ratio table (`hidden_layers=0, 1, 2`),
    reported descriptively, consistent with this project's general
    practice of reporting a ratio trend as descriptive rather than a
    formally tested quantity in its own right -- the formal test of the
    underlying hypothesis is test 3 above, on absolute magnitudes.

## What would change this plan after the fact

Nothing above will change after results are inspected, following the
same discipline as every prior pre-registration in this project.

## Implementation note on run reliability

Following the precedent established by every architecture-generalization
experiment in this line, the runner script checkpoints each seed's
results to disk immediately on completion and resumes from the last
completed seed on restart.
