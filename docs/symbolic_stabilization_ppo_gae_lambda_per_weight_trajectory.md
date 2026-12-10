# Per-Weight Trajectory Inspection of PPO's Growth Anomaly

**Status: pre-registered, no data collected yet.**

## Motivation

Sections 7.30-7.32 established that PPO at `gae_lambda=0.0` shows a
genuine, continuing, three-point growth dose-response (N=1: 0.0091, N=2:
0.0322, N=3: 0.0574) -- the only facilitation effect found anywhere in
this research program, where every other tested architecture and
hyperparameter shows genuine interference (shrinkage). That chain of
experiments established *that* the effect is real and graded, entirely
from the aggregate endpoint metric (`proxy_dependence`). It did not look
at *how* the effect happens mechanically. Section 7.27 (S23) faced an
analogous "is this real, now how does it happen" transition for the
optimizer finding, and resolved it by tracking the decorrelated symbol's
own input-weight column directly through the intervention phase, rather
than reasoning only from the endpoint. This experiment applies the same
method here.

One adaptation is needed: S23's agents (`LinearSGDAgentWrapper`,
`LinearRMSpropAgentWrapper`) are bare linear models, so the decorrelated
symbol's "own weight" is unambiguous (a single weight-matrix column feeding
directly into the action logits). PPO's `ActorCriticNet`
(`agents/ppo_agent.py`) has a hidden layer (`shared`: `Linear(input_dim,
32)` + `ReLU`, feeding both the actor and critic heads), so there is no
single weight connecting the target symbol's cue bit directly to an action
logit. The natural analog is the first layer's weight column for the
target symbol's input feature (`net.shared[0].weight[:, FEATURE_INDEX]`,
a 32-dimensional vector feeding every hidden unit) -- the only point in the
network where that feature's information enters at all, structurally
equivalent to S23's tracked column.

## What this tests

Does the growth anomaly localize to this one weight column -- i.e., is the
decorrelated symbol's own first-layer weight column *less decayed* (or
actively growing) over the intervention phase at N=3 than at N=1 -- or does
the growth happen through some other channel (hidden-unit interactions with
the companion symbols' own weight columns, or the critic) that this specific
instrumentation point cannot see?

## Design

Reuses S26/7.32's exact environment and PPO configuration
(`MultiSymbolCueValidityEnv`, validity=0.95, `gae_lambda=0.0`,
`ACQUISITION_EPISODES=800`, `INTERVENTION_EPISODES=1500`, `BLOCK_SIZE=50`,
giving 30 intervention blocks, identical to S23's own block count).
Two conditions, matching S23's two-condition comparison structure: N=1 and
N=3 (the two extremes of the confirmed dose-response). Decorrelate arm
only (no naive control needed -- this tracks the decorrelated weight's own
trajectory, not a persistence magnitude comparison against a floor,
following S23's own precedent of dropping the naive arm for this kind of
instrumentation). 30 seeds per condition, seed base `73_000_000 +
condition_index*10_000 + seed` (fully disjoint from every prior range).

A gradient hook on `net.shared[0].weight`, following S23's exact mechanism,
records the target feature's gradient-column L2 norm on every `backward()`
call within a block (there are `epochs x num_minibatches` such calls per
PPO `update()`), averaged per block as a descriptive secondary measure.
The weight column's own L2 norm is snapshotted at the start of intervention
and at checkpoint blocks 5, 15, 30 (identical checkpoints to S23).

## Primary analysis

One pre-registered family, Holm-corrected across the 3 checkpoints: at each
checkpoint block, compare N=3's retained weight-column-norm fraction
(`||w_col(block)|| / ||w_col(intervention_start)||`) against N=1's, via
the same `compare_groups`/Cohen's d machinery S23 used.

## Reading rules (fixed in advance)

- **N=3's retained fraction significantly exceeds N=1's at block 30**
  (Holm-corrected): the growth localizes to this one weight column -- the
  decorrelated symbol's own first-layer weights are measurably more
  protected from decay (or actively reinforced, if the fraction exceeds
  1.0) as the symbol count grows, extending the confirmed aggregate
  dose-response to the per-weight grain, mirroring S23's own role for the
  optimizer finding.
- **No significant difference at block 30**: the growth mechanism is not
  localized to this weight column; it must run through some other channel
  (hidden-unit interactions with the companion symbols' own columns, or the
  critic network) that this instrumentation point cannot see. Reported
  honestly as a negative/uninformative result at this specific probe, not
  as evidence the effect itself is spurious (Sections 7.31-7.32 already
  established the effect is genuine).
- Whether the retained fraction exceeds 1.0 (active growth within
  intervention, not merely slower decay) is reported descriptively,
  regardless of which reading above holds, since it distinguishes two
  qualitatively different mechanisms (active reinforcement vs. protected
  retention) but is not itself a pre-registered hypothesis test.

## What this does not test

This does not explain *why* a second-layer-free linear model (S23's own
agents) or any other tested architecture never shows this pattern -- only
whether the effect, already confirmed real, is visible at this one specific
weight. It also does not instrument the critic head or the companion
symbols' own weight columns; a null result here would motivate exactly
that as the next step, not performed in this experiment.
