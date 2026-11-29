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
