# PPO Learning-Rate Sweep: Does Slower Convergence Preserve a Detectable Single-Symbol Baseline?

## Status
Pre-registered. No data collected yet.

## Motivation

`docs/research_report.md` Section 13.2 item 5 proposes a systematic PPO
hyperparameter sweep (learning rate, clip range, GAE lambda, entropy
coefficient). The entropy-coefficient slice (`docs/cue_validity_ppo_entropy_coefficient_sweep.md`,
Section 7.12) is now closed: raising `entropy_coef` genuinely prevents
the entropy collapse Section 7.9 diagnosed, but does so identically in
both the `decorrelate` and `naive_total_matched` arms, so it cannot by
itself produce a working baseline. This experiment targets a mechanism
distinct from that one.

Section 7.9's diagnosis is that PPO's actor logits lose their
cue-conditioned differences as policy entropy collapses toward zero
over a *fixed* episode budget (800 acquisition + 1500 intervention,
fixed from the original diagnostic). The entropy-coefficient experiment
tested whether adding an explicit anti-collapse force (a larger entropy
bonus) helps; it does not, because that force is agnostic to whether
the cue is informative. Learning rate offers a different lever on the
same fixed-budget constraint: convergence speed, not the presence of an
anti-collapse force. A smaller learning rate should mean the policy
simply has not progressed as far along the same entropy-collapse
trajectory by episode 2300 -- the final readout would catch the policy
"younger," with entropy (and therefore cue-conditioned logit
differences, if any are present at that point) less washed out, purely
because less total gradient-descent progress has been made in the same
wall-clock number of episodes.

This is again a genuine two-sided question. A smaller learning rate
could leave too little total policy change to show *any* detectable
difference from a from-scratch naive arm (both arms would look closer
to their shared random initialization), which would produce a null for
the opposite reason -- insufficient learning, not washed-out learning.
Finding the right learning rate, if one exists, is not guaranteed to
fall inside the range tested here.

## What this tests

Does lowering PPO's learning rate, alone, produce a single-symbol
persistence effect distinguishable from the existing default-configuration
null, by leaving the policy less converged (and so less entropy-collapsed)
at the same fixed episode budget?

This addresses the learning-rate component of `docs/research_report.md`
Section 13.2 item 5, and -- like the entropy-coefficient experiment --
would, if successful, supply the non-null on-policy baseline
`docs/mission_playbook.md` Tier 3 item 9 needs to make the actual
multi-symbol interference question testable for PPO.

## Design

Reuses the same total-episode-matched `N=1` design as the
entropy-coefficient sweep and Section 7.9's own retest, unchanged in
every respect except `lr`: same environment, acquisition budget (800
episodes), intervention/total budget (1500 / 2300 episodes), block
size (50), metric (`proxy_dependence`), and two validity levels (0.5,
0.95). `entropy_coef` stays at the existing default (0.01); only `lr`
varies.

Two new `lr` levels are tested, both below the default (`3e-4`):
**1e-4** (~3x lower) and **3e-5** (10x lower). The default itself is
not rerun; Section 7.9's own n=30 result remains the reference null
this experiment compares against descriptively.

For each of the 2 learning-rate levels x 2 validity levels (4 cells),
15 fresh seeds, disjoint from every other PPO experiment's seed range
(seed base `40_000_000 + lr_index*10_000 + validity_index*1_000 +
seed`):

- **`decorrelate` arm**: `PPOAgent(feature_dim=6, seed=seed, lr=<level>)`,
  800 acquisition episodes, then decorrelate and continue for 1500
  intervention episodes. Final `proxy_dependence` read after
  intervention.
- **`naive_total_matched` arm**: a fresh `PPOAgent(feature_dim=6,
  seed=seed+1_000_000, lr=<level>)` trained for the full 2300 episodes
  entirely in the already-decorrelated environment -- the same
  total-episode-matched control used throughout this PPO line.

Final policy entropy is recorded for both arms at both checkpoints as
a diagnostic measure of whether the predicted "less collapsed" state
actually occurs (entropy should sit measurably higher than the default
configuration's own final values, e.g. Section 7.9's n=30 result or
the entropy-coefficient experiment's `entropy_coef=0.01` reference
point) -- not part of the formal test, but necessary to interpret
whatever the primary result shows.

## Primary analysis

For each of the 4 cells (`lr` in {1e-4, 3e-5} x validity in {0.5,
0.95}): two-sided t-test and Cohen's d, `decorrelate` vs.
`naive_total_matched`, on `abs(final_proxy_dependence)`. Holm-Bonferroni
correction applied across all 4 cells as one pre-registered family.

**Fixed success criterion, stated before data collection**: at least
one of the 4 cells shows a significant (post-correction) difference in
the predicted direction (`decorrelate` mean > `naive_total_matched`
mean). If so, learning rate supplies a working PPO baseline and
Tier 3 item 9 is unblocked by this route. If no cell survives
correction, learning rate (in the two ranges tested) is ruled out as
the fix, alongside entropy coefficient; clip range and GAE lambda
remain open.

## What this does not test

This does not test clip range or GAE lambda, item 5's remaining two
hyperparameters. It does not itself run the multi-symbol interference
test; that is a necessary follow-up only if this experiment finds a
working configuration. It does not revisit Section 7.9's own
default-configuration result or the entropy-coefficient experiment's
already-closed result.
