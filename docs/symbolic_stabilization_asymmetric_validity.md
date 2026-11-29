# Symbolic Stabilization: Asymmetric-Validity Companion Sweep, Pre-Registration

Written and committed before any results from this experiment exist.
Direct continuation of `docs/symbolic_stabilization_padded_control.md`'s
finding: a companion symbol at validity 0.0 (a dummy, this project's own
term) produces a small shrinkage (0.1099 to 0.0978), while a companion at
validity 0.95 (fully informative, from `docs/symbolic_stabilization_identity_experiment.md`)
produces a much larger one (0.1099 to 0.0501). Both of those values
already exist; this experiment adds the one missing point needed to ask
whether interference scales *continuously* with the companion's own
validity, or whether it is closer to a step function (any genuinely
nonzero validity producing roughly the same large interference).

## What this tests

Target symbol 0 fixed at validity 0.95 throughout (matching every prior
experiment in this line); companion symbol 1's validity set to **0.5**
(the one new condition), decorrelating only symbol 0. Combined with the
already-committed companion=0.0 and companion=0.95 points, this gives a
three-point dose-response along a new axis (companion validity, holding
target validity fixed), directly testable against the two simplest
readings: continuous scaling (companion=0.5's magnitude falls strictly
between the 0.0 and 0.95 points) versus a step function (companion=0.5
behaves like companion=0.0, i.e. "any real interference effect requires
near-ceiling companion validity") or the opposite step (companion=0.5
already behaves like companion=0.95).

## Design

- Environment: `MultiSymbolCueValidityEnv(cue_validities=[0.95, 0.5], cue_phase=target_phase=4)`.
- Agent: the same `MultiSymbolLinearAgentWrapper` and hyperparameters as
  every condition in this line, unchanged (`feature_dim=7`,
  `action_count=5`, identical shape to every N=2 experiment already run,
  so no new shape/action-count confound is introduced here -- this
  experiment only varies the companion's *validity*, not the environment's
  shape, which is the one axis the padded-control experiments did not
  vary).
- 15 seeds, same episode budget (3000 acquisition, 1500 intervention).
- Two arms, targeting symbol 0 only (symbol 1 is never decorrelated; it
  remains at validity 0.5 throughout): `decorrelate_0` (acquisition with
  symbol 0 at 0.95 and symbol 1 at 0.5; then `env.decorrelate(symbol_id=0)`;
  continued training) and `naive_0` (fresh agent, symbol 0 pre-decorrelated,
  symbol 1 at 0.5 from episode 1, post-intervention budget only).

## Metrics

`proxy_dependence` for symbol 0, via the same exact-probe method used
throughout this line.

## Success / failure criteria (fixed before data collection)

Two pre-specified, Holm-Bonferroni-corrected (family of 2) comparisons of
this condition's `decorrelate_0` `|final_proxy_dependence|` against:

1. **Companion=0.95** (`results/symbolic_stabilization_identity_summaries.csv`,
   `decorrelate_0`, mean 0.0501). If **not significantly different**,
   companion validity 0.5 already produces the full interference effect
   (supports a step-function reading at a validity at or below 0.5).
2. **Companion=0.0** (`results/symbolic_stabilization_padded_control_summaries.csv`,
   `decorrelate_0`, mean 0.0978). If **not significantly different**,
   companion validity 0.5 produces no more interference than a fully
   uninformative companion (supports a step-function reading requiring
   near-ceiling companion validity).

If this condition's mean is significantly different from *both*
reference points, and falls between them, that supports continuous
scaling with companion validity; this is reported as the result either
way, not assumed in advance.

A secondary, uncorrected manipulation check: `decorrelate_0` vs. this
condition's own `naive_0`, confirming persistence is still present here
at all.

## What would change this plan after the fact

Nothing above will change after results are inspected, following the same
discipline as every prior pre-registration in this project.

## Result

**Both pre-registered comparisons are significant: companion validity
0.5 is different from both endpoints and falls strictly between them.**

| companion validity | mean \|proxy_dependence\| for target symbol |
|---:|---:|
| 0.0 (dummy) | 0.0978 |
| 0.5 | 0.0815 |
| 0.95 (fully valid) | 0.0501 |

- Companion=0.5 vs. companion=0.95: significantly larger (d=20.15, holm
  p<0.0001). Interference has not saturated by companion validity 0.5;
  a fully-valid companion produces substantially more than a half-valid
  one.
- Companion=0.5 vs. companion=0.0: significantly smaller (d=-8.13, holm
  p<0.0001). A half-valid companion is not equivalent to no companion
  either.

**Neither step-function reading survives: interference scales
continuously with the companion's own validity, not all-or-nothing at
either end.** This directly extends the binary present/absent finding
(`docs/symbolic_stabilization_padded_control.md`) to a graded one: the
*degree* to which a concurrently-present symbol is genuinely predictive,
not just whether it is predictive at all, determines how much it
interferes with persistence on another symbol.

**A descriptive observation**: a straight-line interpolation between the
companion=0.0 and companion=0.95 points would predict approximately
0.073 at companion=0.5; the observed value (0.0815) sits above that,
closer to the companion=0.0 end. This is suggestive of a sub-linear
(concave) relationship between companion validity and interference
strength over this range -- a modest companion validity interferes less
than a straight-line reading from the two endpoints would suggest -- but
this is based on three points and is not a fitted or statistically
tested claim about the functional form.
