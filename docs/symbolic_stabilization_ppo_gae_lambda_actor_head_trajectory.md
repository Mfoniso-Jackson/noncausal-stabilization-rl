# Locating PPO's Growth Anomaly: Hidden-Layer Amplification vs. Actor-Head Weighting

**Status: pre-registered, no data collected yet.**

## Motivation

Section 7.33 found the growth anomaly does not localize to the decorrelated
symbol's own first-layer weight column (`net.shared[0].weight[:,
FEATURE_INDEX]`): N=3's retained/grown fraction of that column was not
significantly different from N=1's at any checkpoint, and the small
difference present (roughly a percentage point) is far too small to
account for the aggregate metric's 6.3x N1-to-N3 ratio. This leaves two
remaining loci, both downstream of that already-ruled-out weight column,
through which the growth could run:

1. **Hidden-layer amplification.** The probe methodology
   (`probe_q_values`, `experiments/symbolic_stabilization_identity_experiment.py`)
   holds every non-target symbol's cue bit at 0 in both the "present" and
   "absent" conditions, so the only input difference between the two
   probes is the target's own bit -- meaning the *pre-activation*
   difference these probes produce is exactly `net.shared[0].weight[:,
   FEATURE_INDEX]` (the already-measured, barely-different column). But
   the network's ReLU nonlinearity means the *post-activation* hidden
   difference depends on which hidden units are active at the baseline
   (target-absent) input -- a baseline that depends on `net.shared[0]`'s
   full weight matrix and bias, learned differently at N=1 vs. N=3. A
   near-identical weight-column delta could therefore be nonlinearly
   amplified into a much larger hidden-activation difference at N=3 than
   at N=1, purely through differing ReLU gating patterns.
2. **Actor-head weighting.** Downstream of the hidden layer, the actor
   head (`net.actor_head`, a `Linear(32, action_dim)`) maps the hidden
   representation to action logits. Even if the hidden-activation
   difference itself is comparable across N, the actor head's own weight
   row for the causal action (`actor_head.weight[ACTION_CAUSAL, :]`) could
   itself grow or be weighted differently as N grows, amplifying a
   comparable hidden signal into a larger logit difference.

This experiment measures both candidate loci directly, splitting the
"where does the growth enter" question the way Section 7.33 split "is it
the input weight."

## What this tests

Two independent questions, measured on the same training runs (paired by
seed) to keep the comparison tight:

- Does the **hidden-activation difference** between target-present and
  target-absent probes (L2 norm of `shared(x_present) - shared(x_absent)`,
  post-ReLU) grow disproportionately more at N=3 than at N=1 over the
  intervention phase?
- Does the **actor head's causal-action weight row**
  (`actor_head.weight[ACTION_CAUSAL, :]`) grow or retain more of its norm
  at N=3 than at N=1 over the intervention phase?

## Design

Reuses S26/7.32-7.33's exact environment and PPO configuration
(`MultiSymbolCueValidityEnv`, validity=0.95, `gae_lambda=0.0`,
`ACQUISITION_EPISODES=800`, `INTERVENTION_EPISODES=1500`, `BLOCK_SIZE=50`,
30 intervention blocks). Same two conditions as Section 7.33: N=1 and N=3,
30 seeds per condition, seed base `74_000_000 + condition_index*10_000 +
seed` (fully disjoint from every prior range). Checkpoints at blocks 5,
15, 30, matching Sections 7.27/7.33.

At each checkpoint, the hidden-activation difference is computed by
replicating `probe_q_values`'s exact probe construction (phase=
`TARGET_PHASE`, every symbol's cue bit 0 except the target's, toggled
present/absent) but reading `net.shared(x)` (the post-ReLU hidden vector)
instead of the final logits. The actor-head row norm is read directly from
`net.actor_head.weight[ACTION_CAUSAL, :]`. Both are normalized to a
retained/grown fraction relative to their own value at intervention start,
exactly as Section 7.33 did for the input weight column.

## Primary analysis

Two independent families, each Holm-corrected across its own 3
checkpoints (not combined with each other, since they test two
conceptually distinct, independently falsifiable loci):

1. **Hidden-delta family**: N=3's retained/grown hidden-activation-delta
   norm fraction vs. N=1's, at blocks 5, 15, 30.
2. **Actor-head family**: N=3's retained/grown actor-head causal-row norm
   fraction vs. N=1's, at blocks 5, 15, 30.

## Reading rules (fixed in advance)

- **Hidden-delta family significant, actor-head family not**: the growth
  is a nonlinear amplification effect in the hidden layer's ReLU gating,
  not a change in how the actor head weights a comparable signal.
- **Actor-head family significant, hidden-delta family not**: the hidden
  representation's sensitivity to the target cue is comparable across N,
  but the actor head itself learns to weight that signal more strongly as
  N grows.
- **Both significant**: the growth is distributed across both loci; report
  the relative magnitude of each contribution descriptively, without
  forcing a single-cause story.
- **Neither significant**: the growth does not localize to either probed
  locus either, narrowing the remaining candidates to something not
  directly instrumented here (e.g. the critic head, which was not
  measured, or a property of the training dynamics -- advantage
  normalization, clipping -- rather than any single weight or activation).

## What this does not test

This does not instrument the critic head (`net.critic_head`) or the
advantage-normalization/clipping machinery in `PPOAgent.update()`, both of
which remain candidate mechanisms if neither locus here is implicated. It
also does not explain *why* PPO specifically (vs. every other tested
architecture) shows this pattern at either locus, even if one is
implicated.
