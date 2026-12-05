# Symbolic Stabilization: Does the Long-Run Extinction Result Extend to Interference, and to the Full-Extinction Architecture? Pre-Registration

Written and committed before any results from this experiment exist.
Testing S21, Future Research item 6
(`docs/symbolic_stabilization_report.md` Section 14). Direct
continuation of two results this report's own Future Research list left
explicitly open:

- Section 7.10 extended the single-symbol (`linear_raw`, N=1) case to a
  10x post-intervention budget (15,000 episodes) and found the
  originally-censored effect fully resolves, given enough time: a slow
  transient, not a stable equilibrium. That experiment deliberately held
  N=1 (no multi-symbol interference) to isolate the extinction-timescale
  question from the capacity-sharing question. Whether the same
  conclusion holds once interference is already suppressing the effect
  (N=2) was left untested.
- Section 7.11 found that `neural_raw`'s N=2 own-effect is not
  significant at the standard 1,500-episode budget -- interference fully
  extinguishes this architecture's already-smaller single-symbol effect,
  rather than merely shrinking it the way `linear_raw` and `recurrent_gru`
  (Section 7.12) do. Whether "already at the floor" at 1,500 episodes is
  the final word, or whether (as Section 7.10 found for a different
  case) a seemingly-stable short-budget read conceals a slower dynamic
  that only shows up given much more training, was left untested.

## What this tests

Two independent long-run (15,000-episode post-intervention, 10x the
standard 1,500) conditions, each extending already-validated machinery
unchanged, asking whether either of the above conclusions changes under
10x more training:

- **Condition A (linear, N=2, interference-suppressed):** does the
  surviving N=2 interference-suppressed persistence effect (established
  at the standard budget in Sections 7.3/7.5) also fully resolve to the
  naive-control floor given 10x training, the way the N=1 case did in
  Section 7.10?
- **Condition B (neural, N=2, already-at-floor):** does `neural_raw`'s
  N=2 result, already statistically indistinguishable from naive at the
  standard budget, change in either direction given 10x training, or
  does it remain indistinguishable?

No direction is predicted in advance for either condition; all four
outcomes (A resolves / A persists; B stays at floor / B diverges) are
genuinely informative and none is treated as a null result to be
explained away, following the same discipline as Section 7.10.

## Design

- **Condition A**: reuses
  `experiments/symbolic_stabilization_identity_experiment.py`'s
  `MultiSymbolLinearAgentWrapper`, `make_env`, `epsilon_schedule`,
  `read_metrics_for_symbol`, unchanged. `cue_validities=[0.95, 0.95]`,
  decorrelating symbol 0 (`env.decorrelate(symbol_id=0)`), 15 seeds, the
  same 3,000-episode acquisition budget as every other experiment in
  this lineage.
- **Condition B**: reuses
  `experiments/symbolic_stabilization_neural_architecture_experiment.py`'s
  `MultiSymbolNeuralAgentWrapper`, `make_env`, `epsilon_schedule`,
  `train_episode`, `read_metrics_for_symbol`, unchanged. Same
  `cue_validities`, decorrelated symbol, seed count, and acquisition
  budget as Condition A.
- Both conditions' post-intervention budget is extended to **15,000
  episodes** (10x standard), in 50-episode blocks (300 blocks total),
  exactly mirroring Section 7.10's extension of the single-symbol case.
- Both conditions run a `decorrelate_0` arm and a budget-matched
  `naive_0` arm (fresh agent, decorrelated environment from episode 1,
  trained for the same extended budget), following this project's
  established naive-control convention.
- `proxy_dependence` and CDS are recorded at every block (300
  checkpoints) for the decorrelate arm of each condition, not only at
  the final block, so the full trajectory is visible -- this is what let
  Section 7.10 catch CDS's surprising non-monotonic behavior rather than
  reading only an endpoint.
- Given the longer expected runtime (Condition B trains an MLP via Adam
  for 10x as many episodes as Section 7.11), results are checkpointed
  per (condition, arm, seed) as they complete, so an interrupted run can
  resume without repeating finished work.

## Metrics

`proxy_dependence` (primary, both conditions), `extinction_half_life`
(secondary, CDS-based, reported descriptively as in Section 7.10 --
"remains censored" is itself informative regardless of the primary
test's outcome).

## Success / failure criteria (fixed before data collection)

Two pre-registered tests, Holm-Bonferroni corrected as one family of 2
(both ask the same shape of question -- "has this effect reached the
naive floor by episode 15,000" -- for a different condition):

1. **`long_run_interference_linear`**: `compare_groups` on Condition A's
   final-block `|proxy_dependence|`, decorrelate_0 vs. naive_0, both at
   the full 15,000-episode budget. Non-significant (p >= 0.05 after
   correction) would indicate the interference-suppressed effect still
   fully resolves given enough time, paralleling Section 7.10; a
   persisting significant difference would indicate interference and
   the long-run resolution dynamic interact -- suppression by a
   competing symbol does not merely shrink the effect but also changes
   its long-run fate.
2. **`long_run_floor_neural`**: `compare_groups` on Condition B's
   final-block `|proxy_dependence|`, decorrelate_0 vs. naive_0, both at
   the full 15,000-episode budget. Non-significant would confirm
   "already at the floor" is the final word for this architecture even
   given 10x training; a significant difference emerging only at this
   extended budget would mean the standard 1,500-episode budget was
   itself too short to detect a real, slower-building effect for this
   architecture -- the same kind of short-budget illusion Section 7.10
   ruled out for the N=1 linear case, but now found instead of ruled
   out.

Both tests use the same `compare_groups`/Holm-Bonferroni machinery used
throughout this report. `extinction_half_life` (censored or not, for
each condition's decorrelate arm) is reported directly, not corrected,
as a single descriptive quantity per condition rather than a hypothesis
test, exactly as Section 7.10 treated it.

## What would change this plan after the fact

Nothing above will change after results are inspected, following the
same discipline as every prior pre-registration in this project.
