# Does PPO's Growth Anomaly Continue as a Genuine Dose-Response Through N=3?

**Status: pre-registered, no data collected yet.**

## Motivation

Section 7.30 (S26) found that PPO at `gae_lambda=0.0` shows a second-symbol
effect that *grows* (not shrinks) from N=1 to N=2 -- the opposite direction
from every other architecture and hyperparameter tested in this report.
Section 7.31's padded-shape control then confirmed this growth is
substantially genuine (only 10.7%/32.0% shape-attributable across the two
arms), not a measurement artifact. This leaves a natural, cheap next
question, directly mirroring how every other dose-response finding in this
report has been extended (Sections 7.4, 7.6, 7.19 for the original N=1-to-N5+
shrinking dose-response): **does the growth continue monotonically to N=3,
or was N=2 a one-off?**

This matters because a continuing monotonic dose-response (even if growing
rather than shrinking) would place this result structurally alongside every
other finding in this report -- a graded phenomenon, not an isolated
anomaly -- and would narrow the space of candidate mechanisms (a true
"more concurrently-valid symbols" effect, rather than something specific to
exactly two symbols). A plateau or reversal at N=3 would argue against a
simple monotonic mechanism and point toward something more specific to the
two-symbol case (e.g. a specific interaction between PPO's rollout/advantage
structure and exactly one competing symbol).

## What this tests

Reuses S26's exact harness
(`experiments/symbolic_stabilization_ppo_gae_lambda_interference_experiment.py`),
adding one new symbol count, `num_symbols=3`, with `cue_validities=[0.95,
0.95, 0.95]`, target_symbol=0, 30 seeds, fully disjoint seed base
(`72_000_000 + seed`). N=1 and N=2 values are **not rerun** -- loaded
directly from S26's own committed checkpoint
(`results/symbolic_stabilization_ppo_gae_lambda_interference_checkpoint.csv`),
following the same reuse precedent as the padded-shape control
(Section 7.31).

## Primary analysis

Two pre-registered tests, Holm-corrected as one family:

1. **`N3_own_effect`**: N=3 decorrelate_0 (fresh) vs. N=3 naive_0 (fresh,
   total-episode-matched). Is PPO's persistence effect still detectable
   with two competing valid symbols present?
2. **`interference_N3_vs_N2`**: N=3 decorrelate_0 (fresh) vs. N=2
   decorrelate_0 (S26 checkpoint). Does the magnitude continue growing from
   N=2 to N=3, in the same direction as the N=1-to-N=2 step?

One uncorrected, purely descriptive comparison (`interference_N3_vs_N1`:
N=3 decorrelate_0 vs. N=1 decorrelate_0, S26 checkpoint) situates N=3
relative to the original baseline, for context, not a hypothesis test.

## Reading rules (fixed in advance)

- **Both primary tests significant, `N3_own_effect` correctly signed, and
  `interference_N3_vs_N2` showing further growth** (N=3 magnitude > N=2's):
  the growth anomaly is a genuine, continuing dose-response -- a third data
  point confirming a monotonic, graded phenomenon structurally like every
  other finding in this report, just running in the opposite direction.
- **`N3_own_effect` significant but `interference_N3_vs_N2` not significant,
  or significant in the shrinking/plateauing direction**: the effect
  plateaus after N=2 -- a bounded, non-monotonic anomaly specific to small
  symbol counts, not an open-ended dose-response. Reported as such, not
  forced into the "continuing dose-response" reading.
- **`N3_own_effect` not significant or wrong-signed**: the effect does not
  survive to N=3 at all; this would itself be a notable, reportable
  reversal, requiring its own diagnosis before further interpretation.

## What this does not test

This does not explain the underlying mechanism in either case -- it only
establishes the shape of the dose-response (continuing, plateauing, or
reversing) through one additional data point. A mechanistic account (why
PPO at `gae_lambda=0.0` facilitates rather than interferes at all) remains
a separate, open question regardless of this experiment's outcome.
