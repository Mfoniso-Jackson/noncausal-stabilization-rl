# Target-Validity Sweep: Is Interference Monotonic in the Target's Own Validity? Testing S24

Written and committed before any results from this experiment exist.

## Why

Future Research item 4 (`docs/symbolic_stabilization_report.md`
Section 7.22, testing S19) established that a less-valid target symbol
(0.5) retains proportionally less of its own persistence under
competition (34.5%) than a highly-valid one (0.95, 45.6%) -- interference
is graded in the target's own validity, not fixed. That experiment
tested only two points and explicitly left open "whether the
relationship is monotonic or itself a further dose-response across
more values." This experiment adds two interior points (target
validity 0.65 and 0.8, companion fixed at 0.95 as in every other N=2
experiment in this report) to test monotonicity directly, rather than
inferring a trend from two endpoints alone.

## Design

- **N=1 baselines, new**: `linear_raw`, target validity in {0.65,
  0.8}, via `experiments/cue_validity_proxy_dependence_experiment.py`'s
  `run_pretrained_arm` (`decorrelate_after_acquisition=True`) and
  `run_naive_arm`, both already generic over validity and unchanged.
  15 seeds each.
- **N=2, new**: target validity in {0.65, 0.8}, companion fixed at
  0.95, via new `run_decorrelate_arm(target_validity, seed)` /
  `run_naive_arm(target_validity, seed)` functions mirroring
  `experiments/symbolic_stabilization_target_validity_architecture_experiment.py`'s
  own structure exactly (itself a direct copy of
  `symbolic_stabilization_identity_experiment.py`'s N=2 machinery with
  only the target validity parameterized), reusing
  `MultiSymbolLinearAgentWrapper`/`make_env`/`epsilon_schedule`/
  `read_metrics_for_symbol` unchanged. 15 seeds each.
- **Reused, not rerun**: target validity 0.5 and 0.95, at both N=1 and
  N=2 (`results/cue_validity_proxy_dependence_summaries.csv`,
  `results/symbolic_stabilization_target_validity_summaries.csv`,
  `results/symbolic_stabilization_identity_summaries.csv`), all
  already established in Sections 7.2 and 7.22.
- Four target-validity points total, ordered: 0.5, 0.65, 0.8, 0.95.

## Metrics

`proxy_dependence` for the target symbol, via the same exact-probe
method used throughout this line. Primary quantity: the absolute
N1-to-N2 drop at each validity point (`N1_mean - N2_mean`), matching
S19's own primary metric. Retention ratio (`N2_mean / N1_mean`)
reported descriptively alongside, as in S19 and S22.

## Success / failure criteria (fixed before data collection)

**Primary family (3 cells, Holm-Bonferroni corrected together, per
`docs/multiple_comparison_correction.md`'s policy): consecutive-pair
difference-in-differences tests** on the absolute drop, between each
adjacent pair of the four ordered validity points: (0.5 vs 0.65), (0.65
vs 0.8), (0.8 vs 0.95). This tests whether the drop changes
step-by-step across the ordered range, not just between the two
original endpoints.

**Monotonic** if all three pairwise comparisons point in the same
direction (the drop consistently increasing, or consistently
decreasing, across the ordered validity points) **and** at least one
survives Holm correction -- consistent, corrected evidence of a trend,
not just a qualitative impression.

**Not monotonic** if the signs are mixed across the three comparisons
(the relationship is non-monotonic, e.g. dips or peaks in the middle)
regardless of significance.

**Flat / no detectable trend** if no comparison survives correction
and the signs are not even consistently ordered -- a valid, reportable
outcome, not a failure of the experiment.

**Secondary (uncorrected, descriptive), following S19's own
convention**: own-effect checks at each new validity level
(`decorrelate_0` vs. `naive_0` at N=2, target validity 0.65 and 0.8),
confirming a real effect exists before interpreting its magnitude;
naive-baseline sanity checks against the already-established 0.5/0.95
naive magnitudes, guarding against the kind of hidden confound found
and fixed in Sections 7.9/7.16-7.17 of this report's own history.

Null or non-surviving results at any point are valid, reportable
outcomes, including a genuinely flat relationship.

## What would change this plan after the fact

Nothing above will change after results are inspected, per the
discipline followed throughout this lineage.
