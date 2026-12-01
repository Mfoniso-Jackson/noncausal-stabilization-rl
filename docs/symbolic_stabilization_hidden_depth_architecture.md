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

## Result

**S11 is not supported, and not merely "unsupported" -- the data point
in the opposite direction from what it predicted. Hidden-layer depth,
once properly isolated from the optimizer and hyperparameters that
differ between `linear_raw` and every Adam-based agent in this line,
does not drive interference severity.**

**Primary family (Holm-corrected):**

| test | group A mean | group B mean | stat | raw p | holm p | Cohen's d | significant |
|---|---:|---:|---:|---:|---:|---:|---|
| `hidden_layers=0` N2 own-effect | 0.0108 | 0.0077 | 2.311 | 0.0284 | 0.0568 | 0.873 | False |
| `hidden_layers=1` N2 own-effect | 0.0071 | 0.0047 | 1.472 | 0.1523 | 0.1523 | 0.556 | False |
| S11 key test (DiD, depth 0 vs. 2) | 0.0537 | 0.0212 | -7.549 | 0.0000 | 0.0000 | n/a | True |

**Retention ratios (descriptive):**

| hidden_layers | N1 | N2 | retention ratio |
|---:|---:|---:|---:|
| 0 (linear, Adam-trained) | 0.0645 | 0.0108 | **16.7%** |
| 1 | 0.0317 | 0.0071 | 22.4% |
| 2 (reused `neural_raw`) | 0.0265 | 0.0053 | 19.9% |

**Neither own-effect test survives correction.** `hidden_layers=0`'s
N=2 own-effect is suggestive but not significant after correction
(holm p=0.057, raw p=0.028, d=0.87); `hidden_layers=1`'s is nowhere
close (holm p=0.152, d=0.56). Even the purely linear condition does not
show a robust, corrected-significant surviving effect at N=2 -- already
a first hint that this architecture does not behave like `linear_raw`.

**The key pre-registered test is significant, but in the direction
opposite to what S11 predicted.** S11 predicted `hidden_layers=2` would
show a *larger* absolute N1-to-N2 drop (more severe interference) than
`hidden_layers=0`. Instead, `hidden_layers=0`'s absolute drop (0.0537)
is more than double `hidden_layers=2`'s (0.0212): z=-7.549, p<0.0001,
with `hidden_layers=0` showing the larger drop, not the smaller one.

**This inversion is explained by the same absolute-vs-proportional trap
this project already learned to watch for in
`docs/symbolic_stabilization_uncertainty_interference_interaction.md`.**
`hidden_layers=0`'s N=1 baseline (0.0645) is more than double
`hidden_layers=2`'s (0.0265) -- depth changes the *single-symbol*
magnitude substantially, not just the N1-to-N2 ratio, so a larger
absolute drop from a larger starting point is not evidence of more
severe proportional interference. The retention ratios are the more
informative comparison here, and they tell a clear, different story:
**0.167, 0.224, 0.199 for depths 0, 1, 2 -- not a monotonic trend, not
even a clearly ordered one. All three cluster in the same ~17-22% band.**
The purely linear condition, trained with `neural_raw`'s own
Adam/replay/target-network machinery, shows essentially the *same*
severe proportional interference as the two-hidden-layer network --
nothing resembling `linear_raw`'s ~46% retention.

**Net reading: hidden-layer depth is ruled out as the driver of the
retention-ratio pattern noticed in
`docs/symbolic_stabilization_experts_architecture.md`.** Combined with
that experiment's own finding (ruling out weight-tying across symbols)
and the attention experiment's diagnostic (ruling out flat entanglement,
via the no-attention ablation showing the same inflation), this is now
the third specific representational/architectural explanation tested
and ruled out. What remains different between `linear_raw` and every
other architecture tested in this entire research line -- including
this experiment's own `hidden_layers=0` condition, which matches
`linear_raw`'s lack of a hidden layer exactly -- is the optimizer and
its associated hyperparameters: `linear_raw` uses a hand-written
SGD-style delta rule (`agents/dqn_agent.py::DQNAgent`, no Adam, a
different learning rate, replay size, batch size, and target-update
frequency), while every other architecture in this line, including this
one, uses Adam with replay and a target network matched to `neural_raw`'s
own established values. This experiment does not test the
optimizer/update-rule hypothesis directly; it is offered as the next,
now substantially better-motivated, candidate explanation, having
narrowed the field from "representation" (ruled out on three separate,
independently-tested axes) to "learning dynamics."

## Implementation note on run reliability

Following the precedent established by every architecture-generalization
experiment in this line, the runner script checkpoints each seed's
results to disk immediately on completion and resumes from the last
completed seed on restart.
