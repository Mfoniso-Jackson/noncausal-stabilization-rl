# A Narrower Causal Ablation: Pin the Divisor Only During Intervention

**Status: pre-registered, no data collected yet.**

## Motivation

Two prior attempts (Sections 7.38-7.39, mission playbook Tier 2 item 14)
pinned both N=1 and N=3 to a single fixed advantage-normalization divisor
for the **entire** training run (acquisition and intervention alike) and
found this confounded the intervention: both conditions' own-effect sizes
shrank rather than sharpened when the sample was doubled, with no sign of
a resolving power problem. The most likely cause: forcing a single
constant across the whole run disrupts each condition's own adaptive,
self-consistent normalization during **acquisition** -- the phase that
establishes the baseline persistence level the own-effect test depends
on -- for a reason that has nothing to do with the growth-anomaly
question at all.

Section 7.35's own advantage-std measurements were taken specifically
during the **intervention** phase (blocks 1-30 of `INTERVENTION_BLOCKS`,
after `env.decorrelate()`), not during acquisition. The growth anomaly
itself is a property of what happens after decorrelation. There is no
reason the ablation needs to touch acquisition at all.

## What this tests

A narrower, more surgical version of the same causal question. Both
conditions train **acquisition** exactly as every other PPO experiment in
this chain does -- `fixed_adv_std=None`, standard per-block adaptive
normalization, completely unperturbed. Only once `env.decorrelate()` is
called does `agent.fixed_adv_std` get set to the same shared constant used
before (0.2313, N=1's own empirical intervention-phase mean from Section
7.35), and only the 30 intervention blocks run under that pinned value, for
both N=1 and N=3. This isolates exactly the channel in question --
whether equalizing the decorrelation-phase normalization scale removes the
growth anomaly -- without perturbing the phase that establishes each
condition's baseline learning. No change to `PPOAgent` is needed:
`fixed_adv_std` is already read fresh on every `update()` call, so setting
it after acquisition and before the first intervention block is sufficient.

The naive-matched arm has no real acquisition phase (its environment is
already decorrelated from the start), but it must still be pinned for
exactly the same number of blocks as the decorrelate arm's intervention
phase (`INTERVENTION_BLOCKS`), not its full total episode budget --
otherwise it would spend more blocks under the fixed divisor than the
decorrelate arm does, confounding the own-effect comparison with an
unmatched pinned-block count rather than isolating the intervention-phase
channel alone. So the naive arm runs its first `ACQUISITION_BLOCKS`
unpinned and its last `INTERVENTION_BLOCKS` pinned, for the same total
episode budget as before, matching the decorrelate arm's pinned/unpinned
split exactly.

Entirely fresh data, 30 seeds per condition to start (matching the first
attempt's sample size, since this is a different design, not a power
rerun of either prior attempt), fully disjoint seed base (`84_000_000` for
N=1, `85_000_000` for N=3).

## Primary analysis

Same three pre-registered tests, Holm-corrected as one family, same
labels as both prior attempts:

1. `ablation_N1_own_effect`
2. `ablation_N3_own_effect`
3. `ablation_interference_N3_vs_N1`

## Reading rules (fixed in advance)

- **Both manipulation checks significant and correctly signed, and
  `ablation_interference_N3_vs_N1` is *not* significant, or significant in
  the shrinking/standard direction**: the advantage-std channel, isolated
  to the intervention phase specifically, is causally necessary --
  Section 7.35's mechanism is confirmed causally.
- **Both manipulation checks significant, but `ablation_interference_N3_vs_N1`
  remains significant in the growing direction, comparable in magnitude to
  the unablated N=1-vs-N=3 comparison (d=2.670)**: a genuine falsification
  of the causal reading, reported as such.
- **A result in between**: partial support, residual flagged as
  unexplained.
- **A manipulation check fails again, even with the narrower intervention-
  only design**: this would rule out the "whole-run disruption" diagnosis
  from Sections 7.38-7.39 as the full explanation, and would call for
  retiring this specific ablation approach rather than a third redesign,
  reporting the causal question as not resolvable by directly pinning the
  divisor at all.

## What this does not test

Same scope limits as both prior attempts. It additionally does not test
whether the growth anomaly's own-effect dependence on acquisition-phase
dynamics (left untouched here, by design) itself matters -- only whether
the intervention-phase normalization channel, in isolation, is causally
sufficient to produce or remove the anomaly.
