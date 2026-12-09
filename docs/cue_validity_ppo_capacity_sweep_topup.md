# PPO Capacity Sweep: Seed Top-Up (n=15 -> n=30)

Written and committed before any results from this top-up exist.

## Why

`docs/cue_validity_ppo_capacity_sweep.md` found PPO's capacity curve
(widths 16, 32, 64) was not monotonic the way DQN's is: effect size
weakest at width 16 (d=0.10/0.21), peaking at the default width 32
(d=0.32/0.54), and reversing sign at width 64 (d=-0.29/-0.13), all at
n=15 per cell and none surviving Holm correction. The main
persistence-comparison top-up (`docs/cue_validity_ppo.md`, "Seed
top-up") subsequently resolved the default-width case to a clean null
at n=30 (d=0.075/0.305), and `docs/research_report.md`'s Limitations
explicitly deprioritized topping up the capacity sweep given that
resolution: "a sweep around an effect that itself did not survive is a
lower priority than it first appeared."

This top-up is run anyway, by explicit request, to close the item
rather than leave it open on the strength of a priority judgment alone.
It settles whether widths 16 and 64 are genuinely non-monotonic/
sign-reversed or, like the default width, underpowered noise at n=15.

## Design

- **New data**: seeds 15-29 (15 new seeds) for both new widths (16, 64)
  at both validity levels (0.5, 0.95), both arms (`decorrelate`,
  `naive_total_matched`). Reuses `run_decorrelate_arm` and
  `run_naive_arm_total_matched` from
  `experiments/cue_validity_ppo_capacity_sweep_experiment.py`
  unchanged -- same architecture, same total-episode-matched naive
  control, same 800-episode acquisition / 1500-episode intervention
  budget.
- **Combined analysis**: the new 15 seeds are combined with the
  existing 15 (seeds 0-14, in
  `results/cue_validity_ppo_capacity_sweep_summaries.csv`) for n=30 per
  arm per width per validity level. The reused width-32 cells
  (`load_reused_width32`, drawing on
  `results/cue_validity_ppo_retest_summaries.csv` and
  `results/cue_validity_ppo_total_matched_naive_summaries.csv`) are
  already at n=30 from the main comparison's own top-up and are
  included unchanged.
- **No recalibration**: no hyperparameters, architecture, or budgets
  change from the original capacity sweep.

## Metrics

`final_proxy_dependence` (`|value|`), the same exact-probe metric used
throughout this environment.

## Success / failure criteria (fixed before data collection)

Same criterion as the original sweep: the full 6-cell family (widths
16, 32, 64 x validity 0.5, 0.95) is Holm-Bonferroni corrected together.
A cell is supported if its Holm-corrected p < 0.05 AND
`decorrelate_mean > naive_mean` (same direction requirement as every
other comparison in this lineage). Width 32's cells are expected to
replicate the main comparison's n=30 null (not independently
re-tested, since its data is unchanged) but are still included in the
corrected family, as in the original pre-registration.

Null or non-surviving results at any width are valid, reportable
outcomes, including no change in the qualitative capacity-curve shape.

## What would change this plan after the fact

Nothing above will change after results are inspected, per the
discipline followed throughout this lineage.
