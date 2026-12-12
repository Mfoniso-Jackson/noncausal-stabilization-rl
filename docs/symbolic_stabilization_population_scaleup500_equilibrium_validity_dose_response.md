# Population-Scale Equilibrium-Validity Dose-Response, 25x Population-Size Scale-Up (P6), Pre-Registration

Written and committed before any data for this experiment exists.
Direct continuation of the just-completed scoping work
(`docs/symbolic_stabilization_vectorized_population_simulation_scoping.md`,
Section 6): that document named a mean-field/convergence argument as a
cheaper, complementary path toward the billions-scale question
alongside a vectorized rewrite, but noted it needs more than the two
population-size points (20 from P1/P3, 100 from P4/P5) collected so
far -- two points fit any straight line perfectly and cannot test
whether variance is actually shrinking the way a law-of-large-numbers
argument predicts. This experiment adds the third point, at 500
agents/run, applying P4's and P5's own one-variable-changed template
once more.

## What this tests

**Primary (mechanical replication, same family as P3/P5):** does the
equilibrium-validity dose-response (`none` > `padded` > `half` >
`real`) still replicate at 500 agents/run? Predicted outcome:
replication, as at 100.

**Secondary, and the actual point of this experiment: does run-to-run
variance in the equilibrium validity shrink from 100 to 500 agents
the way a law-of-large-numbers argument predicts?** If the population
feedback loop's realized trajectory is, in the large-N limit,
converging to a deterministic mean-field fixed point, then the
per-run sampling variance of the final-round validity should scale
as `Var(N) ~ sigma^2 / N` for some condition-specific constant
`sigma^2` -- equivalently, `N * Var(N)` should be approximately
constant across population sizes. This is directly testable: compare
`100 * Var(100)` (from P5's own already-collected, already-published
15 runs per condition) against `500 * Var(500)` (this experiment's 15
fresh runs per condition), via an F-test for a hypothesized variance
ratio.

I checked the already-published P3 (N=20) and P5 (N=100) numbers
before writing this: the raw sample standard deviations are `none`
0.010057->0.004661, `padded` 0.009030->0.003069, `half`
0.006049->0.004501, `real` 0.004625->0.001950. Two of these four
ratios (`none`, `real`) sit close to the sqrt(20/100)=0.447 prediction
(0.463, 0.422); two (`padded`, `half`) deviate more (0.340, 0.744).
With only 15 runs per condition per population size, a sample
standard deviation's own relative standard error is large (roughly
19% at n=15), so these two-point ratios are not a real test of the
scaling law -- they are the reason a third point is needed, not
evidence either for or against it. I am not re-testing the 20-vs-100
ratio formally (that data is already known and reported); it is
included here only as context for why this experiment exists.

## Design

**No new environment, agent, or feedback-rule code; no change to any
closed experiment's own script.** This experiment reuses, unmodified
and by direct import, the identical orchestration logic from
`experiments/population_scaleup_equilibrium_validity_dose_response_experiment.py`
(P5), with its two imported population modules swapped for new
500-agent counterparts:
- `experiments/population_endogenous_validity_scaleup500_experiment.py`
  (new, committed alongside this pre-registration): the N=1/no-companion
  machinery at `POPULATION_SIZE=500`, a standalone copy of P4's module
  with exactly one constant changed.
- `experiments/population_multisymbol_endogenous_validity_scaleup500_experiment.py`
  (new, committed alongside this pre-registration): the N=2/companion-
  present machinery at `POPULATION_SIZE=500`, a standalone copy of
  P5's own support module with exactly one constant changed.

Same constants throughout except population size: `POPULATION_SIZE=500`
(P4/P5's `100 x 5`), `BLOCK_SIZE=50`, `ACQUISITION_ROUNDS=60`,
`V_FLOOR=0.1`, `V_CEIL=0.95`, `K_GAIN=5.0`. Same scope reduction as
P3/P5 (acquisition-phase feedback loop only, 60 rounds, no
post-intervention phase).

**Four conditions, 15 independent runs each (this project's standard
replication count, matching P3/P5 exactly so the variance comparison
is apples-to-apples), fully disjoint seeds from every range P1-P5
used:**
1. **`none`**: Seeds `13_000_000 + i*100`.
2. **`padded`** (companion validity 0.0): Seeds `14_000_000 + i*100`.
3. **`half`** (companion validity 0.5): Seeds `15_000_000 + i*100`.
4. **`real`** (companion validity 0.95): Seeds `16_000_000 + i*100`.

## Metric

Identical to P3/P5's: final-acquisition-round realized target-symbol
validity (`validity_trajectory[-1]`).

## Primary analysis (pre-registered)

Identical to P3/P5's: three consecutive-pair comparisons (`none` vs.
`padded`, `padded` vs. `half`, `half` vs. `real`; two-sample t-test and
Cohen's d), Holm-Bonferroni corrected as one family of 3. Same
success/partial/not-supported categories as P3/P5.

## Secondary analysis (pre-registered): variance-scaling test

For each condition, compare this experiment's sample variance at
N=500 against P5's own already-published sample variance at N=100,
via an F-test of the hypothesis that the *true* variance ratio equals
the value a `1/N` scaling law predicts (`100/500 = 0.2`):

```
F_stat = (Var_500 / 0.2) / Var_100         (~ F(14, 14) under H0)
p = 2 * min(F.cdf(F_stat, 14, 14), 1 - F.cdf(F_stat, 14, 14))
```

Four conditions, Holm-Bonferroni corrected as one family of 4 (a
separate family from the primary dose-response test, since it asks a
different kind of question -- about variance, not means).

**Success/failure categories (fixed in advance):**
- **Consistent with 1/N scaling**: none of the four conditions reject
  H0 after Holm correction. This does not *prove* convergence to a
  mean-field limit, but it is the necessary condition for the
  extrapolation argument in the scoping document's Section 6 to be
  usable, and failing to reject with a reasonably powered test (15
  vs. 15 runs) is itself informative.
- **Partially consistent**: some but not all conditions reject H0.
  Reported exactly as that -- which conditions and in which direction
  (variance shrinking faster or slower than predicted) -- not forced
  toward either a positive or negative overall reading.
- **Not consistent**: all four conditions reject H0. This would be a
  genuinely important finding: it would mean the mean-field
  extrapolation argument cannot be used as described in the scoping
  document without further work, regardless of whether the batched
  simulation in that document's Section 3 is ever built.

## Secondary analysis (uncorrected, descriptive)

- **Replication check** against P5's own published 100-agent means
  (same four numbers used in the variance test above).
- **Stability check**: mean absolute difference between round 60 and
  round 55's realized validity, per condition, as in P3/P5.
- **Three-point table**: mean and SD at N=20 (P3), N=100 (P5), and
  N=500 (this experiment) per condition, for the write-up -- purely
  descriptive, not a new statistical test beyond the two above.

## What this does not test

This does not revisit P1-P5's own primary hypotheses. This does not
establish that the system *has* converged to a mean-field limit --
only whether the variance-scaling evidence so far is consistent with
that possibility. This does not test population sizes beyond 500, and
does not build or validate any part of the vectorized-simulation
scoping document's own proposal. If this experiment's result supports
the 1/N scaling reading, the natural next step is either one more
brute-force point (strengthening the regression fit with a fourth N)
or beginning the vectorized rewrite scoped separately -- neither is
attempted here.
