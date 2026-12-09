# Grid neural_interaction_only: Exploration-Matched Confirmation

Written and committed before any results from this experiment exist.

## Why

`docs/cue_validity_grid_neural_reversal_interaction.md`'s second
addendum diagnosed `neural_interaction_only`'s reversed-direction
result at v=0.5 (naive significantly *larger* than decorrelate,
wrong-signed) as a confound: the `naive` arm trained its whole
800-episode budget at the low, fixed intervention epsilon (0.04), with
no exploration-rich phase, while `decorrelate` inherited a
well-explored network from an annealed, high-start 800-episode
acquisition phase. A single diagnostic rerun (not a new pre-registered
comparison) matching `naive`'s exploration schedule to `decorrelate`'s
roughly halved both its variance and mean magnitude, bringing it back
to `decorrelate`'s own floor -- but that run was not itself
significance-tested, and `docs/research_report.md`'s Limitations
explicitly names this gap: "not independently re-confirmed... not a
new pre-registered comparison with its own significance test." This
experiment closes that gap.

## Design

- **Unchanged**: the `decorrelate` arm. Its data is not confounded by
  this issue (it already trains through the same annealed acquisition
  schedule before intervention) and is reused unchanged from
  `results/cue_validity_grid_neural_interaction_summaries.csv` (15
  seeds, both validity levels).
- **New**: an `naive_exploration_matched` arm, replacing
  `run_naive_arm_interaction`'s fixed-epsilon intervention loop with
  the same annealed `epsilon_schedule(ACQUISITION_EPISODES)` used by
  `decorrelate`'s own acquisition phase -- the exact substitution the
  diagnostic run made, now run at the full pre-registered seed count
  (15 seeds, both validity levels, same seed values 0-14 and the same
  `seed + 1_000_000` offset convention used throughout this family) and
  as a proper independent comparison rather than a single-seed
  diagnostic check.
- Everything else (environment, features, architecture, episode
  budget) is unchanged from `cue_validity_grid_neural_reversal_interaction_experiment.py`.

## Metrics

`final_proxy_dependence` (`|value|`), the same exact-probe metric used
throughout this environment.

## Success / failure criteria (fixed before data collection)

Both validity levels (2 cells) are Holm-Bonferroni corrected together,
per `docs/multiple_comparison_correction.md`'s policy.

**Diagnosis confirmed** if, at v=0.5, the reversed-direction result
does not reappear -- i.e. either no significant difference between
`decorrelate` and `naive_exploration_matched` after correction, or a
significant difference in the theoretically-expected direction
(`decorrelate_mean > naive_mean`). Either outcome supports the
diagnosis: the original reversal was the fixed-naive-epsilon artifact,
not genuine anti-persistence.

**Diagnosis not confirmed** if the reversed-direction result survives
Holm correction with `naive_mean > decorrelate_mean` at v=0.5 even
with exploration matched -- this would mean the confound explains only
part of the effect and the result requires further investigation.

v=0.95 is included for completeness (matching the original family's
scope) but is not expected to change, since it showed no significant
own effect either direction in the original experiment.

Null or non-surviving results are valid, reportable outcomes.

## What would change this plan after the fact

Nothing above will change after results are inspected, per the
discipline followed throughout this lineage.
