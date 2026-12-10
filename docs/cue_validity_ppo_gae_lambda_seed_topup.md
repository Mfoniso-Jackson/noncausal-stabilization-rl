# PPO GAE-Lambda=0.0 Seed Top-Up: Is the Lead Real?

## Status
Pre-registered. No new data collected yet.

## Motivation

`docs/cue_validity_ppo_gae_lambda_sweep.md` (Section 7.15) found the
first correction-surviving cell in a four-experiment PPO
hyperparameter chain: at `gae_lambda=0.0`, `v=0.5`, `decorrelate`
significantly exceeds `naive_total_matched` (n=15, p=0.0031, holm
p=0.0124, d=1.223). All four cells in that experiment pointed the
predicted direction, also a first for the chain. But the sibling cell
at the same lambda (`v=0.95`) narrowly missed correction (p=0.057,
holm p=0.170), and the entropy diagnostic ruled out the mechanism the
pre-registration itself proposed (entropy at the significant cell is
not elevated relative to the default configuration; if anything,
slightly lower, and nearly identical between arms) -- leaving the
result statistically present but mechanistically unexplained.

This project has resolved exactly this shape of ambiguity before by
collecting more seeds rather than treating a near-miss as settled
(Section 7.20's p=0.0574 near-miss resolved decisively at 40 seeds in
Section 7.26/S22). The same logic applies here in reverse: a genuinely
real effect should not merely survive more data, it is expected to
survive it; a 15-seed estimate inflated by sampling noise is expected
to shrink toward zero as more seeds are added (the signature already
observed directly in this project's own history, e.g. `docs/cue_validity_ppo.md`'s
seed top-up, where Cohen's d dropped from 0.32/0.54 at n=15 to
0.075/0.305 at n=30).

## What this tests

Does the `gae_lambda=0.0` effect found in Section 7.15 hold up at a
larger sample, at both validity levels, or does it shrink toward the
noise-consistent pattern this project has seen before from an
underpowered estimate?

## Design

Incremental top-up, following the convention of
`docs/cue_validity_ppo.md`'s own seed top-up (add new, disjoint seeds
to the existing data rather than discard and recollect): 25 new seeds
per cell, at seed offsets 15-39 (fully disjoint from the original
experiment's offsets 0-14; `seed_base` is unchanged:
`60_000_000 + 0*10_000 + validity_index*1_000 + seed_offset`, `lambda_index`
fixed at `0` since only `gae_lambda=0.0` is being topped up). Only
`gae_lambda=0.0`, both validity levels (0.5, 0.95), are topped up;
`gae_lambda=1.0` is not (its original result was an unambiguous null,
not a near-miss, and is not re-examined here).

`run_decorrelate_arm`/`run_naive_arm_total_matched` from
`experiments/cue_validity_ppo_gae_lambda_sweep_experiment.py` are
reused unchanged. The new 25-seed data is combined with the already-
collected original 15 seeds per cell (loaded from
`results/cue_validity_ppo_gae_lambda_sweep_summaries.csv`), for a
final n=40 per arm per validity level.

## Primary analysis

Two cells now (one per validity level, both at `gae_lambda=0.0`),
Holm-corrected together as one family: two-sided t-test and Cohen's d
on the combined n=40 `abs(final_proxy_dependence)`, `decorrelate` vs.
`naive_total_matched`, identical methodology to Section 7.15.

**Fixed outcome categories, stated before new data collection:**
- **Confirmed**: both cells significant after Holm correction, in the
  predicted direction. The lead is real; item 9 is genuinely unblocked
  and a multi-symbol follow-up test on PPO at `gae_lambda=0.0` is
  warranted.
- **Partially confirmed**: exactly one cell survives (most likely
  `v=0.5`, already significant at n=15). Read as a validity-specific
  effect, not yet grounds to claim a general PPO baseline exists.
- **Not confirmed**: neither cell survives, or effect sizes shrink
  substantially from the n=15 estimates (the signature of small-sample
  noise, per this project's own prior seed top-up). The lead does not
  replicate; GAE lambda joins the other three hyperparameters as ruled
  out, and item 9 remains blocked.

## What this does not test

This does not explain the mechanism if the effect is confirmed --
Section 7.15's entropy diagnostic already shows it is not reduced
entropy collapse, and a confirmed effect would leave what explains it
genuinely open. It does not test `gae_lambda=1.0` further, and it does
not itself run the multi-symbol interference test; that is a
necessary follow-up only if this experiment confirms the lead.
