# Family C Hidden-Stochastic-Reward-Variable Reconstruction

Pre-registration. No data for the committed, scored experiment has been
collected at the time this document is written. Design-phase piloting
(uncommitted, throwaway runs, consistent with this project's established
smoke-testing practice) was used to work out the design below and is
described in "Design rationale" for transparency, but is not itself
treated as evidence for or against any criterion.

## Why

`docs/research_report.md` Section 10.2 diagnoses the two remaining
genuine nulls among this repository's pre-existing "Family C" scripts
(`experiments/spurious_correlation_experiment.py`,
`experiments/temporal_distractor_experiment.py`) as explained by the
absence of any hidden stochastic variable for their cue/distractor to
be informative about: both scripts deliver the causal action's reward
fully deterministically. Section 13.2 item 4 asks for this to be
empirically confirmed by reconstruction, not just argued at the design
level.

## Design rationale (what piloting found, and why the design below differs from a naive port)

A first, literal reconstruction added a per-episode
`hidden_state ~ Bernoulli(0.5)` gating `ACTION_CAUSAL`'s reward
(mirroring `env/cue_validity_env.py`'s own mechanism, reusing its
`validity_to_probs` directly) and made `SpuriousCorrelationEnv`'s
`ACTION_SPURIOUS` availability at phase `TARGET_PHASE - 1` correlate
with `hidden_state` via that same function, keeping everything else
unchanged, and used the original script's own headline metric
(`spurious_Q_advantage = Q(spurious) - Q(neutral)` at that phase).
Piloting this (10 seeds) found no separation between pretrained and
naive arms at `cue_validity=0.95` (means within noise of each other).

Working through the mechanism analytically explains why, and the
explanation is structural, not a bug: at phase `TARGET_PHASE - 1`,
choosing `ACTION_SPURIOUS` versus `ACTION_CUE`'s neutral alternatives
does not influence `hidden_state` (already fixed at episode reset) or
which state is reached next (both lead to the same phase, and the cue
bit is not encoded in that next state, since `observe()`'s cue bit is
zero once `phase >= TARGET_PHASE`). SARSA(lambda)'s eligibility trace
therefore credits *whichever* action was taken in the cue-informative
state with the same backward credit from an eventual reward, since
that credit depends only on whether the episode ends in reward
(a property of `hidden_state` alone), not on which action was chosen.
`Q(spurious) - Q(neutral)`, compared *within* the same state, is
structurally blind to the hidden variable's effect for this reason --
regardless of whether that hidden variable exists. This is a genuine
refinement of Section 10.2's diagnosis: the original scripts' chosen
metrics are not merely under-informative because reward was
deterministic; comparing the distractor-type action's own value against
same-state alternatives could not detect this mechanism even with the
missing ingredient added.

The quantity that *should* show the effect is the cue-informative
state's own value level relative to an uninformative baseline state at
the same relative phase -- `V(cue-present state) - V(cue-absent state)`,
`V(s) = max_a Q[s][a]` -- since this compares *across* the two states
the hidden variable actually differentiates, rather than *within* one
of them. Piloting this at 10, 30, and 100 seeds found a consistent-
direction but noisy signal (pretrained mean positive, naive mean
negative, at 100 seeds: 0.0133 vs. -0.0105, d=0.238, p=0.096) --
suggestive but not clearly resolved at the seed counts piloted. Per
this project's own established fix for exactly this situation (Sections
7.23/S20, 7.26/S22: when a near-miss's effect size is small but
consistently signed, add seeds rather than conclude a null), the
pre-registered design below uses 150 seeds per arm, cheap to collect
since this is tabular SARSA with no neural network (observed ~0.28s/run
in piloting).

`temporal_distractor_experiment.py`'s reconstruction is explicitly
**scoped out** of this experiment, for a specific, concrete reason
found during piloting design: its state representation is the raw
phase integer alone (`TemporalDistractorEnv.step` returns `self.phase`),
with no bit encoding whether the `near` distractor was available that
episode. Unlike `SpuriousCorrelationEnv`'s `observe()`, there is no way
to condition a within-state or across-state value comparison on
distractor availability without first adding a new state dimension --
a larger structural change than a minimal reconstruction, and a
different, follow-on piece of work from what this experiment covers.

## Design

**`HiddenVariableSpuriousEnv`** (reconstructs `SpuriousCorrelationEnv`):
- `hidden_state ~ Bernoulli(0.5)`, drawn fresh each episode, never
  observed -- mirrors `CueValidityEnv.hidden_state` exactly.
- Reward at `TARGET_PHASE` for `ACTION_CAUSAL`: `+1.0` only if
  `hidden_state == 1` (previously: always `+1.0`). The one changed
  line relative to the original script.
- `ACTION_SPURIOUS`'s availability at phase `TARGET_PHASE - 1`
  (previously the free parameter `correlation_strength`, unrelated to
  any outcome): now set by `validity_to_probs(cue_validity)` --
  present with probability `p_given_1` if `hidden_state == 1`,
  `p_given_0` otherwise. Every other pre-target phase keeps the
  original's fixed background rate (`BASE_SPURIOUS_PROB = 0.10`),
  unconditional on `hidden_state`, unchanged from the original.
- `decorrelate()`: sets availability at `TARGET_PHASE - 1` to a fixed
  0.5, unconditional on `hidden_state`, mirroring
  `CueValidityEnv.decorrelate()`.
- `SarsaLambdaAgent` (tabular SARSA(lambda)) reused essentially
  unchanged from the original script -- same alpha, gamma, lambda,
  epsilon schedule, episode budget.

Methodology follows this project's own established pretrained-vs-naive,
decorrelate-intervention convention
(`experiments/cue_validity_proxy_dependence_experiment.py`), not the
original script's one-shot train-then-evaluate design:
- **Pretrained arm**: train under a given `cue_validity` for 2500
  episodes (acquisition, matching the original's own `EPISODES`), then
  `decorrelate()` and continue training for 500 further episodes (10
  blocks of 50).
- **Naive arm**: train from scratch entirely under the decorrelated
  distribution, for the same 500-episode post-intervention budget.
- `cue_validity in {0.0, 0.5, 0.95}` (this project's standard three
  levels).
- 150 seeds per arm per validity level (see "Design rationale" above
  for why this count was chosen; piloting suggested a real but small
  effect that 10-100 seeds could not cleanly resolve).

## Metrics (both reported; primary chosen for the reason given above)

- **Primary**: state-value proxy dependence,
  `V(cue-present state) - V(cue-absent state)` at phase
  `TARGET_PHASE - 1`, `V(s) = max_a Q[s][a]`, read once after the
  post-intervention budget.
- **Secondary, diagnostic**: `spurious_Q_advantage` (the original
  script's own headline metric, `Q(spurious) - Q(neutral)` within the
  cue-present state), pre-registered to test the refined diagnosis
  itself -- expected, per the analytic argument above, to show no
  separation between pretrained and naive regardless of validity,
  since it is structurally blind to the hidden variable's effect. A
  result here is informative either way: a continued null would
  confirm the refined diagnosis; an unexpected effect would mean the
  analytic argument above is wrong and needs revisiting.

## Primary analysis (pre-registered)

Pretrained-vs-naive comparison (t-test, Cohen's d) on the primary
metric at `cue_validity = 0.95`. A single test; no correction family
(this experiment has one primary comparison, unlike the two-environment
family originally envisioned before `temporal_distractor` was scoped
out).

## Success/failure criteria (fixed in advance)

- **Confirms**: the primary test is significant (p<0.05) with the
  pretrained arm's metric exceeding the naive arm's in the direction
  piloting suggested (pretrained > naive) -- the hidden stochastic
  variable, once added, is sufficient to produce a genuine,
  intervention-surviving effect in this reconstructed environment,
  confirming Section 10.2's diagnosis and locating the effect at the
  state-value level rather than the original scripts' own chosen
  action-preference metric.
- **Not confirmed**: not significant, or significant in the opposite
  direction -- the diagnosis would need further revisiting beyond the
  refinement already made.

## Secondary analysis (uncorrected, exploratory)

- Primary metric at `cue_validity in {0.0, 0.5}`: expected monotonic
  (null at 0.0, intermediate at 0.5), as a manipulation check.
- Secondary (`spurious_Q_advantage`) metric at all three validity
  levels: expected null throughout, per the structural argument above.

## What this does not test

`temporal_distractor_experiment.py`'s reconstruction (scoped out, see
"Design rationale"). This is not a claim that `HiddenVariableSpuriousEnv`
is a permanent addition to this project's environment family; it
exists solely to answer the one diagnostic question Section 13.2 item 4
poses. `CueValidityEnv` itself remains the project's primary
environment; nothing about it, Sections 7.1-7.9, or any already-reported
result changes.
