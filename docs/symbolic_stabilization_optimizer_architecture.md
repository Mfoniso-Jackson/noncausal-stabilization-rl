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

## Result

**Neither clean reading holds: this condition differs significantly from both references. But the direction and magnitude of the shift are themselves informative, and reveal a methodological wrinkle in what "matching hyperparameter values" means across different optimizer algorithms.**

**Primary family (Holm-corrected):**

| test | group A mean | group B mean | stat | raw p | holm p | significant |
|---|---:|---:|---:|---:|---:|---|
| DiD vs. `hidden_layers=0` | 0.0537 | 0.0116 | -9.869 | 0.0000 | 0.0000 | True |
| DiD vs. `linear_raw` | 0.0116 | 0.0598 | 11.843 | 0.0000 | 0.0000 | True |

**Retention ratios:**

| condition | N1 | N2 | retention ratio |
|---|---:|---:|---:|
| `linear_raw` (delta rule, lr=0.015, target_update=50) | 0.1099 | 0.0501 | **45.6%** |
| Adam, `linear_raw` hyperparameters (this experiment) | 0.0183 | 0.0067 | **36.5%** |
| `hidden_layers=0` (Adam, `neural_raw` hyperparameters) | 0.0645 | 0.0108 | **16.7%** |

**Both pre-registered DiD tests are significant**: this condition differs from `hidden_layers=0` and from `linear_raw`. The literal pre-registered verdict is "neither factor alone explains it cleanly." But the retention ratio itself tells a more informative story than the binary significant/not-significant readout: moving only the hyperparameter values from `neural_raw`'s (`lr=1e-3`, `target_update=200`) to `linear_raw`'s (`lr=0.015`, `target_update=50`), while keeping Adam throughout, moves the retention ratio from 16.7% to 36.5% — **closing roughly 69% of the total gap** between `hidden_layers=0` and true `linear_raw` (0.1984 of a 0.2887-point gap), using only a hyperparameter swap, no change to the optimizer algorithm itself. This points toward hyperparameter values, not optimizer algorithm identity, as the larger contributor, even though a real residual gap (the remaining ~31%, and the two significant DiD tests) remains unexplained by hyperparameters alone.

**A methodological complication tempers this reading, and is reported rather than smoothed over.** This condition's own N=1 single-symbol baseline (0.0183) is surprisingly small — smaller than both references (`linear_raw`'s 0.1099, `hidden_layers=0`'s 0.0645) — and its own-effect tests are not significant at either N=1 (d=0.185, p=0.629) or N=2 (d=-0.117, p=0.759), unlike every other condition tested in this entire research line. The most likely explanation: **a learning-rate *value* does not mean the same thing across optimizer algorithms.** Adam normalizes each parameter's step by a running estimate of its own gradient-magnitude history, while `linear_raw`'s hand-written delta rule applies a raw, unnormalized step of size `lr * error / batch_size`. Copying the numeral `0.015` from one to the other does not hold the *effective* step size fixed; here, it appears to have made Adam's updates too large (or otherwise poorly scaled) for stable learning in this specific setting, producing a noisier, weaker, and barely-detectable baseline effect even at N=1. The retention-ratio comparison above is still informative in direction, but should be read as suggestive rather than decisive, given that it rests on an N=1 baseline this noisy.

**Net reading**: hyperparameter values (most likely `target_update` frequency, or the interaction between `lr` and Adam's normalization, rather than `lr`'s raw numeral) appear to explain the majority of the gap between `hidden_layers=0` and `linear_raw`, but this experiment's specific attempt to hold "hyperparameter values" fixed across optimizers was itself imperfect, given that `lr` is not a comparable quantity across a raw delta rule and Adam. A cleaner follow-up would tune Adam's learning rate independently (e.g., via a small sweep) to match `linear_raw`'s N=1 baseline magnitude first, then ask whether *that* matched-baseline condition's retention ratio resembles `linear_raw`'s -- holding effective single-symbol learning strength fixed rather than a raw hyperparameter numeral.

## Implementation note on run reliability

Following the precedent established by every architecture-generalization
experiment in this line, the runner script checkpoints each seed's
results to disk immediately on completion and resumes from the last
completed seed on restart.
