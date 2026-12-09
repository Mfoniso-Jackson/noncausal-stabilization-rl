# Joint Capacity x Representation x Intervention Sweep

Pre-registration. No data has been collected for this experiment at the
time this document is committed.

## Why

`docs/research_report.md` Section 13.2 item 3 names this directly: the
report's three axes -- capacity (Section 7.8/`cue_validity_capacity_sweep.md`),
representation (Sections 7.2/7.4), and intervention type (decorrelate
vs. reverse, Sections 7.3/7.5) -- have so far only been swept one at a
time, each holding the other two at a fixed default. The capacity sweep
(Section 7.8) varied width only for `neural_raw` under `decorrelate`.
Whether the same capacity dose-response (effect shrinking as width
grows) holds for a different intervention (`reverse`) or a different
representation (`neural_interaction_only`, whose decorrelate effect is
already null at the default width) is untested. This experiment adds
the two missing widths (16, 64) to the three cells not yet covered at
non-default capacity: `neural_raw` x `reverse`, `neural_interaction_only`
x `decorrelate`, `neural_interaction_only` x `reverse`. `neural_raw` x
`decorrelate` is not re-run -- Section 7.8 already collected all five
widths {8,16,32,64,128} for that cell; this experiment reuses that data
unchanged as the established reference pattern.

## Design

Reuses `experiments/cue_validity_capacity_sweep_experiment.py`'s
`CapacityAgentWrapper` (already parameterized by `feature_dim` and
`hidden_size`, unchanged) and `experiments/cue_validity_nonlinear_experiment.py`'s
`features_for`, `make_env`, `train_episode`, `read_metrics`,
`epsilon_schedule` (unchanged). `env.reverse()` (already validated,
Sections 7.3/7.5) replaces `env.decorrelate()` for the reverse-intervention
cells.

- Representations: `neural_raw` (feature_dim=6), `neural_interaction_only`
  (feature_dim=8, same interaction-only encoding as Section 7.4).
- Widths: 16, 64 (new). Width 32 (the architectures' existing default)
  is not re-run; its already-committed values are reused for all four
  (representation, intervention) cells below.
- Interventions: `decorrelate`, `reverse`.
- Validity: 0.95 only, the more sensitive level in every prior sweep in
  this report (Sections 7.4, 7.8).
- 15 seeds per new cell (this report's standard seed count for
  single-axis extensions, e.g. Sections 7.4-7.6), each with a matched
  naive-control arm (naive for decorrelate, naive-reversed for reverse).

New cells (6 total, each treatment + naive, 15 seeds):

| representation | intervention | widths |
|---|---|---|
| neural_raw | reverse | 16, 64 |
| neural_interaction_only | decorrelate | 16, 64 |
| neural_interaction_only | reverse | 16, 64 |

Already-collected, reused without re-running:
- `neural_raw` x `decorrelate`, widths {8,16,32,64,128}: `results/cue_validity_capacity_sweep_summaries.csv`.
- `neural_raw` x `reverse`, width 32: `results/cue_validity_neural_reversal_summaries.csv`.
- `neural_interaction_only` x `decorrelate`, width 32: `results/cue_validity_nonlinear_summaries.csv`.
- `neural_interaction_only` x `reverse`, width 32: `results/cue_validity_neural_reversal_summaries.csv`.

## Metric

Treatment arms use the final post-intervention `|proxy_dependence|`
(decorrelate's own final-block metric; reverse's final-block metric,
read identically to Section 7.5's `final_block_proxy_dependence` --
the raw post-intervention value, not the fraction-adapted metric
Section 7.3 introduced, since this experiment's question is about
magnitude at a fixed episode budget across widths, not about reversal
vs. decorrelation's relative speed). Naive arms are read the same way.

## Primary analysis (pre-registered)

For each of the 3 new (representation, intervention) rows: a two-sample
t-test and Cohen's d comparing the treatment arm's final metric
magnitude at width 16 vs. width 64 (15 seeds each), testing whether the
magnitude declines with capacity in the same direction Section 7.8
already established for `neural_raw` x `decorrelate`. Holm-Bonferroni
correction applied across these 3 tests as one family.

**Success/outcome categories** (reported honestly regardless of which
occurs, not chosen after seeing the data):
- **Generalizes**: all 3 tests show a significant decline (width 16 >
  width 64 in magnitude) surviving correction -- the capacity
  dose-response is a general property of this report's architecture
  family, not specific to `neural_raw` x `decorrelate`.
- **Partially generalizes**: 1-2 of 3 survive correction in the
  declining direction.
- **Does not generalize**: none survive correction, or any point in
  the opposite direction -- capacity's effect on magnitude is specific
  to the originally-tested cell, not a general interaction-free
  property.

## Secondary analysis (uncorrected, exploratory)

For each of the 3 new rows, at each of the 2 new widths: a treatment-
vs-naive comparison (t-test, Cohen's d), to establish whether a
detectable effect exists at all at that width before interpreting the
magnitude trend above. This is specifically informative for
`neural_interaction_only`, whose decorrelate effect is already null at
the default width (Section 7.4) -- width 16 (less competing capacity)
could in principle "rescue" a detectable effect, or width 64 could
leave it null as expected. Not corrected; reported as a qualitative
read, consistent with how Section 7.8 reports its own-effect checks.

## What this does not test

This is not a full factorial across all widths already collected for
`neural_raw` x `decorrelate` -- that axis is already established and is
reused as the reference, not re-run. This also does not add a third
intervention type or a third representation; it fills in the three
cells of the existing 2x2 (representation x intervention) design that
capacity was not yet swept across, which is what Section 13.2 item 3
specifically asks for.
