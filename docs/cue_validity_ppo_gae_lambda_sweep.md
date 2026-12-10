# PPO GAE-Lambda Sweep: Does Advantage-Estimator Variance Affect the Single-Symbol Null?

## Status
Pre-registered. No data collected yet.

## Motivation

The last of item 5's four named PPO hyperparameters. Entropy
coefficient (Section 7.12), learning rate (Section 7.13), and clip
range (Section 7.14) are all closed, each ruled out on the same
underlying logic: a lever on how fast or how far the policy's actual
behaviour changes within the fixed 2300-episode budget Section 7.9's
diagnosis turns on.

GAE lambda does not fit that family. It governs the bias-variance
tradeoff of the advantage estimator (`A_t = sum_l (gamma*lambda)^l *
delta_{t+l}`), not the speed or magnitude of the policy update itself.
The weakest, most honest mechanistic story available: a higher lambda
(closer to a Monte-Carlo-style return, higher variance) should produce
noisier advantage estimates than a lower lambda (closer to a one-step
TD estimate, lower bias in variance but more value-function bias), and
noisier per-minibatch gradient signal could partially cancel across
updates rather than consistently sharpening the policy in one
direction, which would be a second, weaker route to the same "slower
effective convergence, less entropy collapse" outcome the already-closed
experiments tested directly. This is considerably more speculative than
the mechanism behind any of the three closed experiments; it is tested
primarily to close out item 5 completely and honestly, not because the
causal story is as strong as entropy coefficient's or learning rate's.

Because there is no strong a priori reason to expect either direction
specifically (the usual default, `0.95`, already sits near the high
end of the typical `[0, 1]` range), this experiment tests both
extremes relative to the default rather than committing to one
direction.

## What this tests

Does moving GAE lambda to either extreme (pure one-step TD, or pure
Monte-Carlo-style return) produce a single-symbol persistence effect
distinguishable from the existing default-configuration null?

## Design

Reuses the same total-episode-matched `N=1` design as the three prior
PPO hyperparameter sweeps, unchanged except for `gae_lambda`: same
environment, acquisition budget (800 episodes), intervention/total
budget (1500 / 2300 episodes), block size (50), metric
(`proxy_dependence`), two validity levels (0.5, 0.95). `lr`,
`entropy_coef`, and `clip_eps` stay at their existing defaults; only
`gae_lambda` varies.

Two levels are tested, both extremes of the valid range: **0.0** (pure
one-step TD, lowest variance) and **1.0** (pure Monte-Carlo-style
return, highest variance). The default (`0.95`) itself is not rerun;
Section 7.9's own n=30 result remains the reference null.

For each of the 2 lambda levels x 2 validity levels (4 cells), 15
fresh seeds, disjoint from every other PPO experiment's seed range
(seed base `60_000_000 + lambda_index*10_000 + validity_index*1_000 +
seed`):

- **`decorrelate` arm**: `PPOAgent(feature_dim=6, seed=seed,
  gae_lambda=<level>)`, 800 acquisition episodes, decorrelate, 1500
  intervention episodes, final `proxy_dependence` read after
  intervention.
- **`naive_total_matched` arm**: a fresh `PPOAgent(feature_dim=6,
  seed=seed+1_000_000, gae_lambda=<level>)` trained for the full 2300
  episodes entirely in the already-decorrelated environment.

Final policy entropy is recorded for both arms as the same diagnostic
used in Sections 7.12-7.14.

## Primary analysis

Same as Sections 7.12-7.14: two-sided t-test and Cohen's d per cell on
`abs(final_proxy_dependence)`, Holm-Bonferroni correction across all 4
cells as one family. **Fixed success criterion**: at least one cell
significant post-correction, in the predicted direction (`decorrelate`
mean > `naive_total_matched` mean) -- stated for completeness, though
with no strong directional prediction, "predicted direction" here is
a bookkeeping convention (same sign test as every other experiment in
this line) rather than a mechanistically derived expectation.

## What this does not test

This is the last of item 5's four named hyperparameters; no further
hyperparameter is queued after this one. It does not revisit Sections
7.9, 7.12, 7.13, or 7.14's already-closed results.
