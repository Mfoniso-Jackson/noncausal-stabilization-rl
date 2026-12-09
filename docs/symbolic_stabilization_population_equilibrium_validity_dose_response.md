# Population-Scale Equilibrium-Validity Dose-Response (P3), Pre-Registration

Written and committed before any data for this experiment exists.
Direct continuation of `docs/symbolic_stabilization_population_multisymbol_endogenous_validity.md`
(hypothesis P2). Mission playbook Tier 2 item 4 names this as the one
remaining targeted follow-up on the population pilots: P1 and P2 both
found clean nulls on their own pre-registered primary comparisons
(self-produced vs. exogenous validity history), but P2's own "Result"
section reported a specific, *purely descriptive* pattern that was
never itself tested: the feedback loop's final-acquisition-round
realized validity (its empirical fixed point) was lower with a real
companion symbol present (mean 0.162) than with a non-informative dummy
companion (mean 0.292) or no companion at all (P1's N=1 case, mean
0.340).

## Why this needs fresh data, not a re-analysis of P1/P2's own numbers

Those three means (0.340, 0.292, 0.162) are already known and already
published in this project's own committed reports. Re-analyzing the
exact same already-collected runs as a new "formal" test of the same
pattern would not be a genuine pre-registration -- the point estimates
would already be known before any test is specified, which is exactly
the thing pre-registration exists to prevent. This experiment therefore
collects entirely new population runs, with fresh seeds disjoint from
every seed range P1 and P2 used, to test the hypothesis the old numbers
only suggested. The old means are reported alongside the new ones
purely as a descriptive replication check, never as part of the formal
test itself.

## What this tests

**P3**: does companion-symbol informativeness causally and
monotonically determine the population feedback loop's own
equilibrium (final-acquisition-round) validity? P1/P2's descriptive
pattern used only two companion-validity points (0.0, 0.95) plus the
no-companion case; this experiment adds one new intermediate companion
validity (0.5) to test whether the relationship is a genuine,
continuous dose-response -- mirroring this project's own established
practice of extending two-point comparisons into dose-response curves
wherever cheap (the single-agent companion-validity axis, Section 7.8;
the target-validity axis, Sections 7.22/7.28) -- rather than a two-
point step that a third, confirmatory point might not replicate as
monotonic.

## Design

**No new environment, agent, or feedback-rule code.** This experiment
reuses, unmodified and by direct import:
- `experiments/population_endogenous_validity_experiment.py`'s
  `make_population`, `epsilon_for_episode`, `train_round`,
  `population_mean_proxy_dependence` (the N=1, no-companion case, P1's
  own machinery).
- `experiments/population_multisymbol_endogenous_validity_experiment.py`'s
  versions of the same four functions (the N=2, companion-present
  case, P2's own machinery), which already accept `companion_validity`
  as a plain parameter to `make_population`/`run_interacting` -- no
  code change is needed to test `companion_validity=0.5`; it is simply
  a new value for an existing parameter.
- The same constants throughout: `POPULATION_SIZE=20`,
  `BLOCK_SIZE=50`, `ACQUISITION_ROUNDS=60`, `V_FLOOR=0.1`, `V_CEIL=0.95`,
  `K_GAIN=5.0`.

**One deliberate scope reduction**: this experiment runs the
acquisition-phase feedback loop only (60 rounds), and stops there. The
question is specifically about the trajectory's own final value, which
is already fully determined once acquisition ends -- P1/P2's
post-intervention phase (decorrelate, 30 further rounds) measures a
different, already-answered question (downstream persistence,
Sections/P2a-e) and contributes nothing to this experiment's own
metric. Dropping it roughly halves each run's cost with zero loss of
information for this specific test.

**Four conditions, 15 independent runs each (this project's standard
replication count), all newly collected:**
1. **`none`** (N=1, no companion): `run_interacting`-style acquisition
   loop from `population_endogenous_validity_experiment.py`, unchanged
   except for stopping after acquisition. Seeds: `5_000_000 + i*100`.
2. **`padded`** (N=2, companion validity 0.0): acquisition-only version
   of `population_multisymbol_endogenous_validity_experiment.py`'s
   `run_interacting(seed_base, 0.0)`. Seeds: `6_000_000 + i*100`.
3. **`half`** (N=2, companion validity 0.5, new): same, with
   `companion_validity=0.5`. Seeds: `7_000_000 + i*100`.
4. **`real`** (N=2, companion validity 0.95): same, with
   `companion_validity=0.95`. Seeds: `8_000_000 + i*100`.

## Metric

Final-acquisition-round realized target-symbol validity
(`validity_trajectory[-1]`) -- one number per population run (15 per
condition), matching P1/P2's own definition of "final-acquisition-
round validity" exactly. The full 60-round trajectory is also recorded
per run, for a secondary stability check (below).

## Primary analysis (pre-registered)

Three consecutive-pair comparisons across the ordered conditions
(`none` vs. `padded`, `padded` vs. `half`, `half` vs. `real`; two-sample
t-test and Cohen's d, `analysis/stats.py`), Holm-Bonferroni corrected
together as one family of 3 -- the same monotonicity-testing convention
Section 7.28 (S24) established for the target-validity axis.

**Success/failure categories (fixed in advance):**
- **Monotonic dose-response**: all three consecutive pairs point the
  same direction (declining, per the descriptive lead: more companion
  informativeness -> lower equilibrium validity) and at least one
  survives Holm correction -- matching S24's own fixed bar for calling
  a relationship "monotonic" rather than two isolated points.
- **Partially supported**: pairs point the same direction but none
  survive correction, or correction is survived but direction is
  inconsistent across pairs.
- **Not supported**: no consistent direction and no pair survives
  correction -- the P1/P2 pattern would be read as having been small-
  sample noise in those two specific, already-reported means, not a
  real effect.

## Secondary analysis (uncorrected, descriptive)

- **Replication check**: each condition's new 15-run mean compared
  descriptively (not formally tested) against the corresponding
  already-published P1/P2 mean (`none` vs. 0.340, `padded` vs. 0.292,
  `real` vs. 0.162) -- confirms the mechanism reproduces with fresh
  seeds before the new `half` point is interpreted alongside it.
- **Stability check**: mean absolute difference between round 60 and
  round 55's realized validity, per condition -- confirms "equilibrium"
  is a fair description (the trajectory has actually plateaued by round
  60) before the primary comparison, which treats round 60 as that
  fixed point, is interpreted.
- **Spread**: min/mean/max final-round validity within each condition
  (as P1 reported for its own single condition), to characterize how
  tight or wide each condition's own distribution is.

## What this does not test

This is not a re-run of P1's or P2's own primary hypotheses (the
self-produced-vs-exogenous comparison); both already have a final,
reported answer (clean nulls) that this experiment does not revisit.
This also does not test downstream post-intervention persistence at
all, for the stated reason above (already fully answered by P2's own
secondary tests). A fifth companion-validity point beyond {0.0, 0.5,
0.95}, or a different `K_GAIN`/`V_FLOOR` parameterization (the other
concrete lead P1's own Result section named), remain open for a further
follow-up if this experiment's result motivates one.
