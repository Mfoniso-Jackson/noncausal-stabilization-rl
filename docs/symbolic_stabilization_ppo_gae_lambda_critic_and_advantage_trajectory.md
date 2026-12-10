# Locating PPO's Growth Anomaly: Critic Head and Advantage-Normalization Dynamics

**Status: pre-registered, no data collected yet.**

## Motivation

Sections 7.33-7.34 ruled out three magnitude-based candidates in turn: the
decorrelated symbol's own first-layer weight column, the hidden-layer's
post-ReLU activation difference, and the actor head's own causal-action
weight row (the latter even significant in the opposite direction from
the hypothesis). None of these three probed quantities grows
disproportionately more at N=3 than N=1, despite the aggregate
`proxy_dependence` metric being 6.3x larger. This rules out "some weight
or activation's magnitude grows bigger with more symbols" as a class of
explanation. Two candidates named in Section 7.33's own "what this does
not test" remain untouched:

1. **The critic head.** Every probe so far has instrumented the *actor*
   side of the network. PPO's advantage signal (`reward + gamma*V(s') -
   V(s)`, at `gae_lambda=0.0`) is computed from the *critic's* value
   predictions, which the actor's policy gradient is driven by. If the
   critic itself develops a persisting belief that the (now-irrelevant)
   target cue predicts value -- exactly the same kind of non-causal
   persistence this entire research program studies in Q-values and
   policy logits -- that belief would drive the actor's updates
   indirectly, without necessarily showing up as a larger actor-side
   weight or activation difference on its own.
2. **Advantage-normalization dynamics.** `PPOAgent.update()` batch-
   normalizes advantages per block (`(advantages - mean) / (std + eps)`)
   before computing the policy loss. If the raw, pre-normalization
   advantage batch has a smaller standard deviation at N=3 than at N=1 --
   plausible if a richer, more decodable multi-symbol state makes the
   critic's value predictions more consistent -- then the same
   normalization step divides by a smaller number, implicitly scaling
   every gradient (including whatever residual signal touches the
   decorrelated symbol's own pathway) more strongly at N=3. This would
   not show up as "a bigger weight" on its own; it would show up as
   faster, larger per-block changes across the board.

## What this tests

Two independent questions, measured on the same training runs (paired by
seed, N=1 vs. N=3) for a tight comparison:

- Does the critic's own probed value-difference (`|V(target-present) -
  V(target-absent)|`, using the identical present/absent probe
  construction as Sections 7.33-7.34, but reading `net.critic_head`
  instead of the actor's logits or `net.shared[0]`) grow disproportionately
  more at N=3 than N=1 over the intervention phase?
- Is the raw (pre-normalization) advantage batch's standard deviation,
  computed once per intervention block via `PPOAgent._compute_gae`
  (called read-only, with no side effects, immediately before the normal
  `update()` call that uses the same computation internally), smaller at
  N=3 than at N=1?

## Design

Reuses S26/7.32-7.34's exact environment and PPO configuration
(`MultiSymbolCueValidityEnv`, validity=0.95, `gae_lambda=0.0`,
`ACQUISITION_EPISODES=800`, `INTERVENTION_EPISODES=1500`, `BLOCK_SIZE=50`,
30 intervention blocks). Same two conditions as Sections 7.33-7.34: N=1
and N=3, 30 seeds per condition, seed base `75_000_000 +
condition_index*10_000 + seed` (fully disjoint from every prior range).
Checkpoints at blocks 5, 15, 30, matching the rest of this chain.

The advantage-batch statistics are captured by calling
`PPOAgent._compute_gae(last_value=0.0)` directly on the rollout buffer
*before* `update()` is called (this method only reads `self.rewards`,
`self.values`, `self.dones` and returns `(advantages, returns)`; it has no
side effects, so calling it once for measurement and then letting
`update()` call it again internally is safe and produces identical
numbers both times).

## Primary analysis

Two independent families, each Holm-corrected across its own 3
checkpoints (not combined with each other, or with Section 7.34's two
families):

1. **Critic-probe family**: N=3's retained/grown critic value-difference
   fraction (relative to its own value at intervention start) vs. N=1's,
   at blocks 5, 15, 30. Directional hypothesis: N=3 grows more than N=1
   (mirroring Section 7.34's actor-side hypothesis).
2. **Advantage-std family**: N=3's raw advantage-batch standard deviation
   vs. N=1's, at blocks 5, 15, 30. No strong directional prediction is
   stated in advance (following the precedent of the original
   `gae_lambda` sweep, Section 7.15 of the companion report, which also
   tested a parameter without a confident directional prior) -- this is
   reported as a two-sided comparison, with the implied amplification
   factor (`1/std`) reported descriptively regardless of significance.

## Reading rules (fixed in advance)

- **Critic-probe family significant** (N=3 grows more, correctly
  signed): the critic itself develops a stronger persisting value-belief
  about the decorrelated cue as N grows, implicating the critic as (at
  least part of) the growth's locus -- a genuinely different kind of
  finding from Sections 7.33-7.34's three magnitude nulls, since it is
  upstream of the actor entirely.
- **Critic-probe family not significant**: the critic's own value
  function does not show disproportionate persistence either, extending
  the "not this component's magnitude" pattern to a fourth probe.
- **Advantage-std family significant, N=3 smaller**: supports the implicit-
  amplification hypothesis -- the same per-block normalization scales
  updates more strongly at N=3, a mechanism that would not appear in any
  single weight's own magnitude trajectory, consistent with Sections
  7.33-7.34's nulls.
- **Advantage-std family not significant, or significant in the opposite
  direction**: the implicit-amplification hypothesis is not supported;
  reported honestly either way.
- The two families are read independently; one supporting the broader
  story and the other not is reported as a mixed result, not forced into
  a single narrative.

## What this does not test

A significant critic-probe result would not by itself fully explain the
growth without a further step connecting the critic's belief to the actor's
realized weight changes (which Sections 7.33-7.34 already measured and did
not find disproportionate) -- it would narrow the search, not close it. A
significant advantage-std result would establish correlation between
normalization scale and symbol count, not a full causal account of why a
richer critic signal would have that specific effect. Neither probe
instruments PPO's clipped-surrogate ratio or the entropy bonus directly.
