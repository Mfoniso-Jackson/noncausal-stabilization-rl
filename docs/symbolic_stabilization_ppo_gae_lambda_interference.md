# Symbolic Stabilization: Does Capacity-Sharing Interference Generalize to PPO at gae_lambda=0.0? Testing S26

## Status
Pre-registered. No data collected yet.

## Motivation

Section 7.21 (S18, `docs/symbolic_stabilization_ppo_architecture.md`)
tested whether capacity-sharing interference generalizes to PPO at its
default configuration and found the question inapplicable: PPO's own
single-symbol persistence effect is null at default hyperparameters
(replicating the companion report's own Section 7.9 finding), so there
was no single-symbol effect for a second symbol to interfere with.

`docs/research_report.md` Sections 7.12-7.16 then ran a four-hyperparameter
sweep on exactly this null, in the companion report's single-symbol
environment. Three hyperparameters were ruled out; the fourth,
`gae_lambda=0.0`, is now a confirmed, non-null, on-policy single-symbol
persistence baseline (Section 7.16, n=40 both validity levels,
p=0.0003/p<0.0001) -- the first anywhere in this research program. This
directly supplies the missing ingredient S18 identified as blocking
the capacity-sharing question for PPO: a real single-symbol effect to
test interference against.

This experiment reruns S18's own design, in this report's multi-symbol
environment, at `gae_lambda=0.0` instead of the default `0.95`. `gae_lambda`
is a dimensionless, bounded ([0,1]) shape parameter of the advantage
estimator, not a scale-dependent quantity like learning rate -- it does
not need recalibration when moving from the single-symbol to the
multi-symbol environment the way Sections 7.16-7.17 of the companion
report found learning rate numerals do across optimizer algorithms.
Applying the same value directly is therefore methodologically sound,
unlike copying a raw learning-rate numeral across algorithms.

## What this tests

1. Does the `gae_lambda=0.0` single-symbol baseline replicate in this
   report's multi-symbol environment at `N=1` (a necessary check before
   interpreting `N=2` at all, following S18's own precedent)?
2. If it replicates, does genuine capacity-sharing interference appear
   at `N=2` -- the actual question S18 could not test?

## Design

Reuses S18's design exactly (`docs/symbolic_stabilization_ppo_architecture.md`,
`experiments/symbolic_stabilization_ppo_architecture_experiment.py`):
same environment (`MultiSymbolCueValidityEnv` via
`experiments.symbolic_stabilization_identity_experiment.make_env`),
same validity (0.95), same acquisition/intervention/total episode
budget (800/1500/2300), same block size (50), same total-episode-matched
naive control, same metric (`proxy_dependence` via
`read_metrics_for_symbol`), same two symbol counts (`N=1`, `N=2`,
target symbol 0).

The only change: `PPOAgent`'s `gae_lambda` is fixed to `0.0` instead of
the default `0.95`, applied identically to every arm (`decorrelate` and
`naive_total_matched`, both `N` values) -- never mixed within a
comparison. 30 seeds per cell, matching S18's own PPO-specific
precedent (not this report's usual 15, given PPO's documented small-sample-noise
history), fully disjoint from every existing seed range in this
repository (seed base `70_000_000 + num_symbols_index*10_000 + seed`).

## Primary analysis

Identical to S18's own three-test, Holm-corrected family:
- **N1_own_effect**: `decorrelate` vs. `naive_total_matched` at `N=1`.
  Must be significant, in the predicted direction, for the baseline to
  have replicated in this environment.
- **N2_own_effect**: `decorrelate` vs. `naive_total_matched` at `N=2`.
- **interference_N2_vs_N1**: `N=2`'s `decorrelate` magnitude vs. `N=1`'s.
  Only interpretable as genuine interference if both own-effect tests
  above are significant; informative about interference only in that
  case, per S18's own documented caution against comparing two
  noise-floor magnitudes to each other.

**Fixed reading rules, stated before data collection:**
- N1 replicates, N2 does not replicate (null): capacity-sharing
  interference fully extinguishes PPO's `gae_lambda=0.0` effect --
  paralleling `neural_raw`'s full-extinction pattern (Section 7.11) at
  a third architecture.
- N1 and N2 both replicate, with a significant interference test in
  the predicted (shrinking) direction: capacity-sharing interference
  generalizes to PPO, partially, like `linear_raw`/`recurrent_gru`.
- N1 does not replicate: the baseline itself does not transfer to the
  multi-symbol environment at `N=1`; N2 is not interpretable and this
  experiment stops at diagnosing why N1 failed to transfer.

## What this does not test

This does not sweep `gae_lambda` further or revisit Sections 7.12-7.16's
own closed results. It does not test whether the mechanism behind
`gae_lambda=0.0`'s effect (still unexplained, per Section 7.16)
changes under multi-symbol competition; that is a natural follow-up
only if N=2 shows a genuine, interpretable interference result.
