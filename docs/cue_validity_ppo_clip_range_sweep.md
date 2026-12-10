# PPO Clip-Range Sweep: Does a Tighter Trust Region Preserve a Detectable Single-Symbol Baseline?

## Status
Pre-registered. No data collected yet.

## Motivation

`docs/research_report.md` Section 13.2 item 5 names four PPO
hyperparameters for a systematic sweep. Entropy coefficient (Section
7.12) and learning rate (Section 7.13) are both now closed, each ruled
out through a distinct mechanism: entropy coefficient resists collapse
symmetrically in both arms; a lower learning rate trades collapse for
undertraining. This experiment tests the third, `clip_eps`
(PPO's trust-region clip range, default `0.2`), which constrains how
far a single update can move the policy's action probabilities
(`ratio = exp(new_log_prob - old_log_prob)` is clamped to `[1-clip_eps,
1+clip_eps]` before the surrogate objective is taken) -- a mechanism
distinct from learning rate's control of raw gradient-step size,
though aimed at a structurally similar goal: slowing how fast the
policy's actual behaviour changes per update, independent of the
per-parameter gradient magnitude learning rate controls.

The reasoning parallels Section 7.13's: a tighter clip range should
mean the policy drifts from its initialization more slowly in terms of
actual behavioural change, even if the underlying gradient step (set
by the learning rate) is unchanged, so the same fixed 2300-episode
readout should again catch the policy "younger," with entropy less
collapsed. This is the same family of lever as learning rate (slow
convergence within a fixed budget) rather than a mechanistically new
one, so the same two failure modes Section 7.13 found (too fast: still
collapses; too slow: undertrained, near-uniform policy) are the most
likely outcomes here too -- this experiment is run to close out item 5
completely and honestly, not because the mechanistic case is as strong
as entropy coefficient's or as novel as learning rate's.

## What this tests

Does tightening PPO's clip range, alone, produce a single-symbol
persistence effect distinguishable from the existing default-configuration
null, by slowing the policy's actual behavioural convergence at the
same fixed episode budget?

## Design

Reuses the same total-episode-matched `N=1` design as the two prior
PPO hyperparameter sweeps, unchanged except for `clip_eps`: same
environment, acquisition budget (800 episodes), intervention/total
budget (1500 / 2300 episodes), block size (50), metric
(`proxy_dependence`), two validity levels (0.5, 0.95). `lr` and
`entropy_coef` stay at their existing defaults; only `clip_eps` varies.

Two new `clip_eps` levels are tested, both below the default (`0.2`):
**0.1** (half) and **0.05** (quarter). The default itself is not
rerun; Section 7.9's own n=30 result remains the reference null.

For each of the 2 clip levels x 2 validity levels (4 cells), 15 fresh
seeds, disjoint from every other PPO experiment's seed range (seed
base `50_000_000 + clip_index*10_000 + validity_index*1_000 + seed`):

- **`decorrelate` arm**: `PPOAgent(feature_dim=6, seed=seed,
  clip_eps=<level>)`, 800 acquisition episodes, decorrelate, 1500
  intervention episodes, final `proxy_dependence` read after
  intervention.
- **`naive_total_matched` arm**: a fresh `PPOAgent(feature_dim=6,
  seed=seed+1_000_000, clip_eps=<level>)` trained for the full 2300
  episodes entirely in the already-decorrelated environment.

Final policy entropy is recorded for both arms as the same diagnostic
used in Sections 7.12-7.13, to read whichever result appears (reduced
collapse vs. undertraining vs. no detectable change) rather than
leaving a null uninterpreted.

## Primary analysis

Same as Sections 7.12-7.13: two-sided t-test and Cohen's d per cell on
`abs(final_proxy_dependence)`, Holm-Bonferroni correction across all 4
cells as one family. **Fixed success criterion**: at least one cell
significant post-correction, in the predicted direction (`decorrelate`
mean > `naive_total_matched` mean).

## What this does not test

This does not test GAE lambda, item 5's remaining hyperparameter,
pursued separately if this result does not resolve the question. It
does not revisit Sections 7.9, 7.12, or 7.13's already-closed results.
