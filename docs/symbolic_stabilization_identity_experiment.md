# Symbolic Stabilization: Persistence-by-Symbol-Identity Experiment, Pre-Registration

Written and committed before any results from this experiment exist.
Direct continuation of `docs/symbolic_stabilization_audit.md` Section 4 and
`docs/multi_symbol_cue_validity_env.md`: the first experiment run on
`MultiSymbolCueValidityEnv`.

## What this tests, precisely

`docs/symbolic_stabilization_audit.md` Section 4 distinguished "non-causal
stabilization" (already proven: persistence scales with a cue's own
validity, representation, etc.) from a stricter "symbolic stabilization"
claim: does persistence depend on something beyond each symbol's own
validity, once more than one symbol is present and competing for the same
agent's representational capacity? With two symbols built identically
(same validity formula, same reward irrelevance, same feature encoding up
to position), there is no meaningful sense in which the symbols have
different "identities" other than which one gets invalidated and which
one doesn't -- so this experiment operationalizes the question as: **does
decorrelating one symbol while a second, equally-valid symbol remains
valid throughout produce a different magnitude of persistence than the
already-established single-symbol case (no competing symbol at all)?**
This tests for capacity-sharing/interference between concurrently-present
symbols, not a property of one symbol being more "symbolic" than another
in the abstract.

A secondary, built-in symmetry check (decorrelating symbol 0 vs. symbol 1,
mirrored) rules out an implementation-specific asymmetry (e.g. action-index
ordering effects) being mistaken for a genuine finding.

## Design

- Environment: `env/multi_symbol_cue_validity_env.py::MultiSymbolCueValidityEnv`,
  `cue_validities=[0.95, 0.95]` (both symbols at the strongest,
  best-established single-cue validity level), `cue_phase = target_phase = 4`
  (matching every decorrelate-style experiment in this lineage).
- Agent: a new `MultiSymbolLinearAgentWrapper`, `agents/dqn_agent.py::DQNAgent`
  with `state_size = env.feature_dim` (7 for 2 symbols),
  `action_size = env.action_count` (5 for 2 symbols), and every other
  hyperparameter identical to this lineage's established `linear_raw`
  settings (`lr=0.015, gamma=0.95, epsilon_start=1.0, epsilon_end=0.04,
  replay_size=8000, batch_size=32, target_update=50, train_frequency=4`).
  No new agent class is introduced beyond parameterizing `DQNAgent`'s
  existing constructor arguments; this is the same algorithm as
  `linear_raw` everywhere else in this project.
- 15 seeds, matching this project's established convention for this
  effect-size scale.
- Episode budget: 3000 acquisition episodes (annealed epsilon 1.0 to
  0.04), 1500 post-intervention episodes (fixed epsilon 0.04), identical
  to every prior `linear_raw` experiment.
- Four arms:
  - `decorrelate_0`: acquisition with both symbols at validity 0.95; then
    `env.decorrelate(symbol_id=0)` only (symbol 1 continues at its
    acquisition validity throughout); continued training for the
    post-intervention budget.
  - `decorrelate_1`: the mirror image (`symbol_id=1` decorrelated, symbol
    0 stays valid). Symmetry check.
  - `naive_0`: fresh agent, environment constructed with symbol 0 already
    decorrelated and symbol 1 valid at 0.95 from episode 1 (matching what
    `decorrelate_0`'s post-intervention environment actually looks like),
    trained for the post-intervention budget only.
  - `naive_1`: the mirror naive control for `decorrelate_1`.
- Probing: the existing exact-probe method (fix `phase = target_phase`,
  set both symbols' `cue_present` bits directly), varying the *target*
  symbol's bit while holding the *other* symbol's bit fixed at 0 (absent)
  as the reference condition, reading `proxy_dependence` via
  `metrics/cue_validity.py` unmodified (the other symbol's own cue action
  folds into `neutral_actions` for this probe, per
  `docs/multi_symbol_cue_validity_env.md`'s metric-reuse design).
  Acquisition-end `proxy_dependence` is also recorded for both symbols in
  every arm, as a manipulation check that both symbols were learned
  symmetrically before any intervention.

## Metrics

`proxy_dependence` (primary), per symbol, per arm. `cue_dependence_score`
(secondary) recorded for continuity but not used in the success criteria
below, consistent with this lineage's established primary/secondary
metric split.

## Success / failure criteria (fixed before data collection)

1. **Own-effect replication** (2 tests, one per symbol): does
   `decorrelate_0` vs. `naive_0` (symbol 0's own `proxy_dependence`) show a
   significant effect in the expected direction (`compare_groups`, p <
   0.05, decorrelate magnitude greater than naive)? Same for `decorrelate_1`
   vs. `naive_1` (symbol 1).
2. **The key comparison**: is `decorrelate_0`'s per-seed symbol-0
   `|proxy_dependence|` distribution different from the already-committed
   single-symbol `linear_raw` decorrelate arm's per-seed `|proxy_dependence|`
   at `v=0.95` (`results/cue_validity_proxy_dependence_summaries.csv`,
   `agent_type=linear_raw, validity=0.95, label=decorrelate`)? A
   significant difference (either direction) is evidence that a
   concurrently-present, still-valid second symbol changes persistence
   magnitude for the first, i.e. a genuine capacity-sharing/interference
   effect distinct from single-cue non-causal stabilization. No direction
   is predicted in advance.
3. **Symmetry check**: is `decorrelate_0`'s symbol-0 effect
   (|proxy_dependence|, decorrelate arm) different from `decorrelate_1`'s
   symbol-1 effect? Expected to be *not* significantly different; a
   significant difference would flag an implementation-specific asymmetry
   requiring further diagnosis before interpreting criterion 2 at all,
   and this will be reported as such, not explained away.

All four tests (two from criterion 1, one each from criteria 2 and 3)
Holm-Bonferroni corrected together as one pre-registered family of 4.

## What would change this plan after the fact

Nothing above will change after results are inspected, following the same
discipline as every prior pre-registration in this project.

## Result

**All four pre-registered tests reach a clean, fully-powered, Holm-Bonferroni-surviving
verdict, and the key comparison is decisive.**

| test | group A | group B | Cohen's d | holm p | verdict |
|---|---:|---:|---:|---:|---|
| own effect, symbol 0 | 0.0501 | 0.0035 | 18.79 | 0.0000 | supported |
| own effect, symbol 1 | 0.0498 | 0.0031 | 16.38 | 0.0000 | supported |
| two-symbol vs. single-symbol | 0.0501 | 0.1099 | -23.79 | 0.0000 | **different** |
| symmetry (symbol 0 vs. symbol 1) | 0.0501 | 0.0498 | 0.13 | 0.7386 | not different (as expected) |

**1. Persistence survives with a second, concurrently-valid symbol present.**
Both symbols show large, highly significant own-effects (d=18.79, d=16.38).
Having a second symbol present and equally valid throughout does not
eliminate persistence for the symbol that gets decorrelated.

**2. But the magnitude is roughly halved relative to the single-symbol
case (0.0501 vs. 0.1099, d=-23.79, the largest effect in this experiment).**
This is the first evidence in this project of something beyond
single-cue non-causal stabilization: a concurrently-present, still-valid
second symbol measurably reduces how strongly the first symbol's
dependence persists after its own correlation is invalidated.

**3. This is not an identity-specific effect and not an implementation
artifact**: the symmetry check confirms symbol 0 and symbol 1 behave
statistically indistinguishably (d=0.13, p=0.74) -- the shrinkage is a
property of *having a second valid symbol present*, not of which specific
symbol (by action-index or encoding position) was invalidated.

## A genuine alternative explanation this experiment cannot rule out, stated plainly

The two-symbol condition differs from the single-symbol baseline in two
ways at once, not one: it has a second, independently-valid *symbol*
(feature_dim 7 vs. 6), **and** it has one more *action* (action_count 5
vs. 4, the second symbol's own dedicated cue-associated action). Under
the same fixed epsilon-greedy exploration schedule and the same episode
budget, a 5-action space spreads the same quantity of random exploration
across more actions than a 4-action space, which could weaken
value-learning for *any* specific action somewhat, including the causal
action and a given symbol's own cue-associated action, independent of
whether a second symbol's information is genuinely informative at all.
**This experiment, as designed, cannot distinguish "a second valid symbol
dilutes capacity/attention for the first" (the symbolic-stabilization-specific
reading) from "a larger action space dilutes exploration density for every
action" (a generic RL exploration-dilution confound unrelated to symbols
specifically).** This is reported as an open question, not resolved by
appeal to plausibility in either direction.

**The disentangling control, proposed but not run here**: a single-symbol
environment artificially padded to the same `feature_dim=7`/`action_count=5`
shape -- one genuinely-valid symbol plus one dummy, uninformative extra
feature (e.g. a constant-zero or pure-noise input) and one dummy, never-
selected-advantageously extra action -- run through the identical
decorrelate-vs-naive comparison. If persistence shrinks by a similar
amount under padding alone (no second genuinely valid symbol, just the
same shape), the shrinkage found here is an exploration/capacity-shape
artifact, not evidence of symbol-specific interference. If padding alone
does *not* reproduce the shrinkage, that would strengthen the case that
this is a genuine multi-symbol effect. This is the natural next experiment
in this line and is not assumed to come out either way in advance.
