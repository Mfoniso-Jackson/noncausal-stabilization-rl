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

## Result

**Neither test is significant; both conditions' long-run behavior
parallels Section 7.10's own single-symbol finding rather than
diverging from it.**

**Condition A (linear, N=2, interference-suppressed)**: at episode
15,000 post-intervention, the decorrelate_0 arm's final
|proxy_dependence| (0.0045) is not significantly different from the
naive_0 arm's (0.0036): t=1.704, p=0.0995, holm p=0.1990, Cohen's
d=0.644. **Criterion 1 is met in the "fully resolves" direction**: the
N=2 interference-suppressed effect, which is still significant at the
standard 1,500-episode budget (Sections 7.3/7.5), also decays to the
naive-control floor given 10x the training, the same resolution Section
7.10 found for the N=1 case. The effect size (d=0.644) is not
negligible for a non-significant result at 15 seeds, so this is read as
"no significant difference detected at this seed count," not as
decisive proof of exact equivalence -- the same caution this project
has applied to other near-threshold results (e.g. Section 7.20).

**Condition B (neural, N=2, already-at-floor)**: at episode 15,000, the
decorrelate_0 arm's final |proxy_dependence| (0.0024) is not
significantly different from naive_0's (0.0022): t=0.222, p=0.8262,
holm p=0.8262, Cohen's d=0.084. **Criterion 1 is met in the "no change"
direction, decisively**: unlike Condition A, this result has a
negligible effect size, not merely a non-significant one -- "already at
the floor" at the standard 1,500-episode budget (Section 7.11) remains
the final word given 10x more training. The short-budget illusion
Section 7.10 found for the N=1 linear case (a seemingly-stable short-run
read that turned out to be an unresolved transient) does not recur
here: there was no concealed slow-building effect for this architecture
at this budget.

**Both conditions replicate Section 7.10's secondary CDS finding.**
`extinction_half_life` remains censored for all 15/15 seeds in both
conditions -- but, exactly as in Section 7.10, not because CDS decays
too slowly. Mean CDS rises away from its acquisition-end baseline in
both conditions (linear: 0.709 to a 0.79 plateau by roughly episode
7,500; neural: 0.711 to a similar 0.79 plateau on a similar timescale)
and never approaches it from either direction. This extends, rather
than merely repeats, Section 7.10's own illustration of why this
project does not rely on CDS as a persistence metric: the same
non-monotonic pattern recurs with a second symbol present and with a
different architecture, not just in the single-symbol linear case it
was first observed in.

**Net reading**: the long-run resolution dynamic Section 7.10
established for the single-symbol case extends cleanly to the
interference-suppressed case (Condition A), and the "already at the
floor" reading of `neural_raw`'s N=2 result (Section 7.11) is confirmed
rather than overturned by 10x more training (Condition B). Future
Research item 6 is answered for both halves of its question: more
training does not reveal anything further in either case tested here.
