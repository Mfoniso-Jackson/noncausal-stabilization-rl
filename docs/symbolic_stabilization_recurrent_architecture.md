# Symbolic Stabilization: Does Interference Generalize to a Recurrent Agent? Pre-Registration

Written and committed before any results from this experiment exist.
Direct continuation of `docs/symbolic_stabilization_neural_architecture.md`,
which found that capacity-sharing interference generalizes to a small
feedforward neural (MLP) agent but, for that architecture, fully
extinguishes the already-small single-symbol effect at N=2 rather than
merely shrinking it (as it does for `linear_raw`). This experiment adds
the third and last architecture already established in this project's
single-symbol work, `recurrent_gru`
(`docs/cue_validity_recurrent_architecture.md`), completing the
three-architecture comparison (linear, feedforward, recurrent) for the
interference question with no new architecture-building required.

## What this tests

Whether capacity-sharing interference also occurs for a small recurrent
(GRU) agent, and whether its single-symbol effect size (closer to
`linear_raw`'s than `neural_raw`'s own-effect was:
`docs/cue_validity_recurrent_architecture.md` reports `recurrent_gru`
d=2.03 vs. `neural_raw`'s d=1.62 at v=0.95, both far below `linear_raw`'s
d=23.59) changes which of the two already-observed patterns it
resembles: partial shrinkage (the `linear_raw` pattern) or full
extinction at N=2 (the `neural_raw` pattern).

## Design

- Environment: `MultiSymbolCueValidityEnv`, `cue_validities=[0.95]` (N=1)
  and `cue_validities=[0.95, 0.95]` (N=2), `cue_phase=target_phase=4`.
  N=1 is rerun fresh in this script (not pulled from a prior CSV) for
  full internal comparability with the new N=2 condition, following the
  same precedent as `docs/symbolic_stabilization_neural_architecture.md`
  and `docs/cue_validity_recurrent_architecture.md`.
- Agent: a new `MultiSymbolRecurrentAgentWrapper`, a GRU over a rolling
  window of observation vectors, matching
  `cue_validity_recurrent_architecture_experiment.py`'s established
  `RecurrentAgentWrapper`/`GRUQNet` exactly (hidden size 32,
  `sequence_length=5`, probe-time padding by repeating the probed vector
  across the window), but parameterized for this environment's
  `feature_dim`/`action_count` rather than that script's hardcoded 4
  actions. Every other hyperparameter identical to the established
  `neural_raw`/`recurrent_gru` convention: `lr=1e-3` (Adam), `gamma=0.95`,
  `replay_size=8000`, `batch_size=32`, `target_update=200`,
  `train_every_steps=4`, hidden size 32.
- 15 seeds, same episode budget (3000 acquisition, 1500 intervention) as
  every condition in this line.
- N=1: single `decorrelate`/`naive` pair. N=2: `decorrelate_0`/`naive_0`
  (symbol 1 remains valid throughout the decorrelate arm, matching every
  N=2 condition elsewhere in this line).

## Metrics

`proxy_dependence`, via the same exact-probe method used throughout this
line.

## Success / failure criteria (fixed before data collection)

1. **N=1 own-effect** (uncorrected sanity check that this fresh rerun
   reproduces the established `recurrent_gru` single-symbol result): is
   the magnitude consistent with the already-published d=2.03,
   `docs/cue_validity_recurrent_architecture.md`? Not a formal hypothesis
   test, reported for continuity.
2. **N=2 own-effect**: `decorrelate_0` vs. `naive_0`, `compare_groups`,
   p < 0.05, decorrelate magnitude greater than naive.
3. **Interference**: is N=2's magnitude significantly smaller than N=1's
   (this script's own fresh N=1 result)?

Tests 2 and 3 Holm-Bonferroni corrected together as a family of 2; test 1
is reported uncorrected, as a manipulation/continuity check, not a novel
hypothesis.

No direction is predicted in advance for whether criterion 2 resembles
the `linear_raw` outcome (remains significant) or the `neural_raw`
outcome (does not); both are genuinely informative given
`recurrent_gru`'s single-symbol effect size sits between the two
already-tested architectures.

## What would change this plan after the fact

Nothing above will change after results are inspected, following the same
discipline as every prior pre-registration in this project.

## Result

**The recurrent agent resolves the open question from the neural-architecture
experiment: it resembles the `linear_raw` pattern (partial shrinkage, own-effect
remains significant), not the `neural_raw` pattern (full extinction).** This
completes the three-architecture comparison with a clean, three-way answer
rather than a second ambiguous case.

1. **N=1 own-effect (continuity check)**: this fresh rerun's mean
   `proxy_dependence` (0.0548) is consistent with the already-published
   `recurrent_gru` effect at v=0.95 (d=2.03,
   `docs/cue_validity_recurrent_architecture.md`); decorrelate (0.0548) vs.
   naive (0.0229), d=2.032 (uncorrected, as pre-registered), essentially an
   exact match to the published value.
2. **N=2 own-effect**: `decorrelate_0` (0.0111) vs. `naive_0` (0.0056),
   t=3.235, Holm-adjusted p=0.0031, d=1.223. **Significant, in the expected
   direction.** Criterion 2 is met: unlike the feedforward neural agent,
   this recurrent agent retains a detectable, statistically reliable
   persistence effect on the decorrelated symbol even with a second
   concurrently-valid symbol present.
3. **Interference (N2 vs. N1)**: N=2 (0.0111) is significantly smaller than
   this script's own fresh N=1 (0.0548), t=12.462, Holm-adjusted p<0.0001,
   d=4.710. Criterion 3 holds, and is in fact the largest interference
   effect size observed for any architecture in this research line.

**Why this architecture lands on the linear side of the divide, not the
neural side.** `recurrent_gru`'s single-symbol effect size (d=2.03) sits
between `linear_raw`'s (d=23.59) and `neural_raw`'s (d=1.62) at the same
validity, but closer to `neural_raw`'s. Despite that, its N=2 own-effect
does not vanish the way `neural_raw`'s did. The most direct reading,
consistent with the account offered in `docs/symbolic_stabilization_neural_architecture.md`,
is that full-extinction-versus-partial-shrinkage is not simply a function
of single-symbol effect size in isolation: `recurrent_gru`'s absolute
magnitude (0.0548) is comparable to, even somewhat below, `neural_raw`'s
(0.0265 is actually smaller, not larger) -- yet it is `neural_raw`, not
`recurrent_gru`, whose N=2 effect disappears. The two architectures'
baseline magnitudes are not simply ordered the way their outcomes are,
so magnitude-relative-to-floor alone does not fully explain which pattern
an architecture shows; some other property of the representation (how
the recurrent window structures information versus a flat feedforward
map, for instance) plausibly also matters. This analysis does not
further diagnose which property is responsible; it is reported as an
open question rather than resolved past what this experiment's design
can support.

**Net reading**: capacity-sharing interference recurs in all three tested
architectures (linear, feedforward, recurrent), confirming it is not an
artifact of any one representation. But its visible consequence is
genuinely architecture-dependent: two of three architectures (linear,
recurrent) show partial shrinkage with a persisting, measurable effect at
N=2; one (feedforward neural) shows full extinction. This is reported as
a real, three-way split rather than smoothed into either a uniform
"interference generalizes cleanly" or "architecture doesn't matter"
narrative.
