# Symbolic Stabilization: Does Interference Generalize to a Neural Agent? Pre-Registration

Written and committed before any results from this experiment exist.
Direct continuation of `docs/symbolic_stabilization_report.md`'s stated
Limitation ("one agent class... whether the dose-response and its
shape/interference decomposition hold for `neural_raw`... is not tested
here") and Future Research item 2.

## What this tests

Whether the capacity-sharing interference effect established for
`linear_raw`-equivalent agents (N=1 to N=2: 0.1099 to 0.0501, d=-23.79)
also occurs for a small neural (MLP) agent, extending H4-style
"different representations show different patterns" to this research
line. `neural_raw` already shows a smaller single-symbol effect than
`linear_raw` (`docs/research_report.md` Section 7.4: d=1.62 vs. d=23.59
at v=0.95); this experiment asks whether it also shows interference when
a second symbol is added, and if so, whether the *relative* magnitude of
that interference differs from the linear case.

## Design

- Environment: `MultiSymbolCueValidityEnv`, `cue_validities=[0.95]` (N=1)
  and `cue_validities=[0.95, 0.95]` (N=2), `cue_phase=target_phase=4`.
  N=1 is rerun fresh in this script (not pulled from a prior CSV) for
  full internal comparability with the new N=2 condition, following the
  same precedent as `docs/cue_validity_recurrent_architecture.md`.
- Agent: a new `MultiSymbolNeuralAgentWrapper`, `agents`-style MLP
  (`MLPQNet`: 2 hidden layers, 32 units, ReLU, matching
  `cue_validity_nonlinear_experiment.py`'s established `neural_raw`
  architecture exactly), parameterized for this environment's
  `feature_dim`/`action_count` rather than that script's hardcoded 4
  actions. Every other hyperparameter identical to the established
  `neural_raw` convention: `lr=1e-3` (Adam), `gamma=0.95`,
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
   reproduces the established `neural_raw` single-symbol result): is the
   magnitude consistent with the already-published d=1.62,
   `docs/research_report.md` Section 7.4? Not a formal hypothesis test,
   reported for continuity.
2. **N=2 own-effect**: `decorrelate_0` vs. `naive_0`, `compare_groups`,
   p < 0.05, decorrelate magnitude greater than naive.
3. **Interference**: is N=2's magnitude significantly smaller than N=1's
   (this script's own fresh N=1 result)?

Tests 2 and 3 Holm-Bonferroni corrected together as a family of 2; test 1
is reported uncorrected, as a manipulation/continuity check, not a novel
hypothesis.

## What would change this plan after the fact

Nothing above will change after results are inspected, following the same
discipline as every prior pre-registration in this project.

## Result

**The effect generalizes in direction but not in degree: for this neural
architecture, interference does not merely shrink the single-symbol
effect, it eliminates it.** This is a genuinely different pattern from
the linear case, not just a smaller version of the same one.

1. **N=1 own-effect (continuity check)**: this fresh rerun's mean
   `proxy_dependence` (0.0265) matches the already-published `neural_raw`
   value at v=0.95 (0.0265, `docs/research_report.md` Section 7.4)
   essentially exactly, confirming the new `MultiSymbolNeuralAgentWrapper`
   reproduces the established single-symbol result before any new claim
   is built on it. Decorrelate (0.0265) vs. naive (0.0085), d=1.623
   (uncorrected, as pre-registered).
2. **N=2 own-effect**: `decorrelate_0` (0.0053) vs. `naive_0` (0.0055),
   t=-0.155, Holm-adjusted p=0.878, d=-0.059. **Not significant, and the
   point estimate is not even in the expected direction.** Criterion 2
   fails. With a second concurrently-valid symbol present, this neural
   agent shows no detectable persistence effect at all on the
   decorrelated symbol: it is statistically indistinguishable from an
   agent that never acquired a dependence on it in the first place.
3. **Interference (N2 vs. N1)**: N=2 (0.0053) is significantly smaller
   than this script's own fresh N=1 (0.0265), t=5.309, Holm-adjusted
   p<0.0001, d=2.007. Criterion 3 holds.

**Why this is a different pattern, not just a noisier version of the
linear one.** In the linear case, N=2's own-effect remained highly
significant (`docs/symbolic_stabilization_identity_experiment.md`:
d=18.79/16.38) even as its magnitude shrank relative to N=1 (0.0501 vs.
0.1099). Here, N=2's own-effect does not merely shrink, it disappears:
the 15-seed mean (0.0053) is tiny relative to N=1's (0.0265) and
statistically flat against the naive floor. The most direct reading is
that this neural agent's single-symbol effect was already much smaller
than the linear agent's (d=1.62 vs. d=23.59 at the same validity,
`docs/research_report.md` Section 7.4), so it had far less room to
shrink before hitting the noise floor; a proportionally similar
interference effect (the linear case's N1-to-N2 ratio is roughly 0.46)
applied to a much smaller starting magnitude lands at a point this
design cannot distinguish from zero. This is consistent with, not a
contradiction of, the capacity-sharing account developed throughout this
research line, it is what that account predicts when the single-symbol
effect being shared starts out close to a representation's noise floor.
No further mechanism is proposed here, consistent with this project's
practice of not reconciling a result past what the data support.

**Net reading**: this is the clearest evidence so far that representation
matters to this research line's central phenomenon, directly extending
H4. Capacity-sharing interference is not an artifact of the linear/tabular
setting; it recurs in a small neural agent with completely different
hyperparameters and a learned nonlinear representation. But its visible
consequence depends on how large the single-symbol effect was to begin
with: for an architecture whose baseline persistence is already weak,
the same qualitative interference mechanism can present as full
extinction of the measurable effect rather than partial shrinkage.
