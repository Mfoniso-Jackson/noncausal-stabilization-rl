# Population-Scale Equilibrium-Validity Dose-Response, 5x Population-Size Scale-Up (P5), Pre-Registration

Written and committed before any data for this experiment exists.
Mission playbook item 12 ("the true population/ecosystem-scale claim")
was opened deliberately with P4
(`docs/symbolic_stabilization_population_scaleup_endogenous_validity.md`),
which scaled P1's single-cue (B1) design from 20 to 100 agents/run and
found clean scale-invariance. P4 tested only the companion report's own
single-cue feedback-loop mechanism. It never touched this report's own
specific contribution -- the equilibrium-validity dose-response P3
established (`docs/symbolic_stabilization_population_equilibrium_validity_dose_response.md`):
that the population feedback loop's own fixed point is graded by a
*concurrent* second symbol's informativeness, not just a property of
the single-cue loop in isolation. This experiment closes that gap: it
is P4's exact scale-up logic (one variable changed, population size,
nothing else), applied to P3's design instead of P1's.

## What this tests

**P5**: does P3's monotonic equilibrium-validity dose-response
(`none` > `padded` > `half` > `real`, in final-acquisition-round
realized validity) replicate at 5x population size (100 agents/run
instead of 20)? This is a scale-invariance test for the multi-symbol/
interacting-population mechanism, mirroring P4's own scale-invariance
test for the single-cue mechanism. The **predicted, supported outcome
is replication** (the same `MONOTONIC DOSE-RESPONSE` verdict P3
reached) -- P4 already found the underlying single-cue feedback
mechanism scale-invariant, so if the dose-response is a genuine
property of the feedback-plus-capacity-sharing mechanism (not an
artifact of training only 20 agents at a time, e.g. a sample-size-
dependent finite-population fluctuation in the realized validity
trajectory), it should reproduce at 100 agents with a comparable
pattern and comparable, not necessarily identical, equilibrium means.

## Design

**No new environment, agent, or feedback-rule code; no change to any
closed experiment's own script.** This experiment reuses, unmodified
and by direct import:
- `experiments/population_scaleup_endogenous_validity_experiment.py`
  (P4)'s `make_population`, `epsilon_for_episode`, `train_round`,
  `population_mean_proxy_dependence` -- the already-validated,
  already-published N=1/no-companion machinery at `POPULATION_SIZE=100`.
  No new code for this half: P4's module is used exactly as published.
- `experiments/population_multisymbol_scaleup_endogenous_validity_experiment.py`
  (new, committed alongside this pre-registration) -- the N=2/
  companion-present machinery at `POPULATION_SIZE=100`, a standalone
  copy of `experiments/population_multisymbol_endogenous_validity_experiment.py`
  (P2) with exactly one constant changed, following P4's own stated
  convention of never retroactively editing a closed experiment's
  script. Exposes only the acquisition-round building blocks this
  design needs; P2's own `run()`/statistics code is not duplicated.
- The orchestration logic itself -- the acquisition-only round loop,
  the four-condition structure, and the primary/secondary statistics --
  is copied unchanged from
  `experiments/population_equilibrium_validity_dose_response_experiment.py`
  (P3), with its two imported modules (`n1`, `n2`) swapped for their
  100-agent counterparts above. P3's own script, data, and report are
  not modified or re-run.
- The same constants throughout, except population size:
  `POPULATION_SIZE=100` (P3's `20 x 5`), `BLOCK_SIZE=50`,
  `ACQUISITION_ROUNDS=60`, `V_FLOOR=0.1`, `V_CEIL=0.95`, `K_GAIN=5.0`.

**Same scope reduction as P3**: acquisition-phase feedback loop only
(60 rounds), no post-intervention phase -- the metric (final-
acquisition-round realized validity) is fully determined once
acquisition ends, and P3's own post-intervention phase answers a
different, already-closed question not reopened here.

**Four conditions, 15 independent runs each (this project's standard
replication count), all newly collected, fully disjoint seeds from
every seed range P1-P4 used:**
1. **`none`** (N=1, no companion, 100 agents): P4's acquisition loop,
   stopped after 60 rounds. Seeds: `9_000_000 + i*100`.
2. **`padded`** (N=2, companion validity 0.0, 100 agents): acquisition-
   only loop using the new scaled n2 module,
   `run_acquisition_n2(seed_base, 0.0)`. Seeds: `10_000_000 + i*100`.
3. **`half`** (N=2, companion validity 0.5, 100 agents): same, with
   `companion_validity=0.5`. Seeds: `11_000_000 + i*100`.
4. **`real`** (N=2, companion validity 0.95, 100 agents): same, with
   `companion_validity=0.95`. Seeds: `12_000_000 + i*100`.

## Metric

Final-acquisition-round realized target-symbol validity
(`validity_trajectory[-1]`), identical in definition to P3's. The full
60-round trajectory is recorded per run for the same stability check
P3 ran.

## Primary analysis (pre-registered)

Identical to P3's: three consecutive-pair comparisons across the
ordered conditions (`none` vs. `padded`, `padded` vs. `half`, `half`
vs. `real`; two-sample t-test and Cohen's d), Holm-Bonferroni corrected
together as one family of 3.

**Success/failure categories (fixed in advance, identical to P3's):**
- **Monotonic dose-response**: all three consecutive pairs decline
  (more companion informativeness -> lower equilibrium validity) and
  at least one survives Holm correction.
- **Partially supported**: pairs point the same direction but none
  survive correction, or correction is survived but direction is
  inconsistent across pairs.
- **Not supported**: no consistent direction and no pair survives
  correction.

**Scale-invariance reading (the actual question this experiment asks,
on top of the categories above):** if the verdict at 100 agents matches
P3's own verdict (`MONOTONIC DOSE-RESPONSE`), the dose-response is read
as scale-invariant, mirroring P4's own framing for the single-cue case.
If the verdict degrades (`PARTIALLY SUPPORTED` or `NOT SUPPORTED`) at
5x population size, that is read as evidence the dose-response (unlike
P4's single-cue finding) is sensitive to population size -- a
genuinely different and more interesting outcome than simple
replication, to be reported exactly as it comes out, not forced toward
either reading.

## Secondary analysis (uncorrected, descriptive)

- **Replication check**: each condition's new 15-run mean at 100
  agents compared descriptively against P3's own already-published
  20-agent means (`none` vs. 0.340, `padded` vs. 0.292, `half` has no
  prior point to compare against since it was itself new in P3, `real`
  vs. 0.162).
- **Stability check**: mean absolute difference between round 60 and
  round 55's realized validity, per condition, confirming the
  trajectory has plateaued by round 60 before the primary comparison
  is interpreted.
- **Spread**: min/mean/max final-round validity within each condition.

## What this does not test

This does not revisit P1/P2/P3's own primary hypotheses, all of which
already have final, reported answers. This does not test population
sizes beyond 100, or population sizes between 20 and 100 (a single
additional point would not establish a dose-response over population
size itself, which is not this experiment's question). This does not
test the single-cue mechanism again (already P4's own closed question).
If this experiment's result motivates a further step, the natural
candidates are a population size beyond 100, or testing whether the
dose-response's own shape (not just its presence) changes with scale --
neither is attempted here.
