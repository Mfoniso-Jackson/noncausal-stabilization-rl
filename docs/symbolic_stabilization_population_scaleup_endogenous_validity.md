# Population-Scale Endogenous Validity: A 5x Population-Size Scale-Up (P4), Pre-Registration

Written and committed before any results from this experiment exist.
This is the deliberate first step of opening mission playbook Tier 3
item 12 ("the true population/ecosystem-scale claim"), per the vision
playbook's refusal list: both single-agent reports' original motivating
question (emergence among potentially billions of interacting agents)
remains untested beyond two small (20-agent) pilots (P1, P2). Per
`docs/symbolic_stabilization_multiagent_ecosystem_scoping.md`'s own
recommendation and this project's standing discipline (isolate one new
variable at a time, as in e.g. Sections 7.6/7.19's N=4..7 dose-response
extensions), this pilot changes exactly one thing relative to P1:
population size, from 20 agents/run to 100 (5x), with every other design
choice -- single-cue (not multi-symbol, the already-validated simpler
case per the scoping doc's own B1-before-B2 recommendation),
feedback-loop parameters, round structure, run count, statistical
methodology -- held identical to P1. Labeled **P4** (not P2/P3, which
are the already-published multi-symbol and equilibrium-dose-response
pilots) to keep it clearly distinct in the population-pilot line.

## What this tests

**P4 (primary, mirrors P1 exactly)**: at 5x P1's population size, does a
population whose acquisition-phase cue validity is produced by that
population's own aggregate behaviour (via the identical feedback loop)
still show the same null -- no detectable difference in post-
decorrelation, population-level cue-dependence -- relative to a
population exposed to the same realized validity trajectory supplied
exogenously? P1 found a clean null at 20 agents/run; this pilot asks
whether that null is a property of the mechanism (expected to replicate
at any population size this feedback rule and parameterization
produces) or an artifact specific to a population this small (which
would be the first sign that scale itself matters, motivating a
dedicated follow-up before any further scale-up).

**Secondary, descriptive (mirrors P1's own secondary checks)**: does the
feedback loop still converge to a consistent equilibrium validity across
independent runs at 5x population size, and is that equilibrium's level
comparable to P1's own published 0.340 mean (Future Research item 8,
`docs/symbolic_stabilization_report.md`)? The feedback rule
(`V_FLOOR + K_GAIN * reliance`) does not mechanically depend on
population size, so the equilibrium level is *expected* to be similar,
but this is an empirical check, not an assumption -- a larger population
could in principle produce a noisier or systematically different
aggregate `reliance` signal (the quantity the feedback rule reads),
since it is itself a population mean over more agents.

## Design

**No new environment or machinery.** Every mechanism P1 built
(`env/cue_validity_env.py::CueValidityEnv`, the round-based training
loop, the feedback function, the trajectory-matched naive control,
run-level statistics) is reused as-is; this pilot is a fresh data
collection with `POPULATION_SIZE` changed, written as a new, standalone
script (`experiments/population_scaleup_endogenous_validity_experiment.py`)
rather than modifying P1's own already-published, closed script, per
this project's standing convention of never retroactively editing a
closed experiment's own runner.

- `POPULATION_SIZE = 100` (P1's `POPULATION_SIZE = 20` x 5).
- `NUM_RUNS = 15` (unchanged from P1 -- same convention, same
  statistical power target for the primary comparison).
- Acquisition: 60 rounds x 50 episodes/agent (unchanged from P1).
- Post-intervention: 30 rounds x 50 episodes/agent (unchanged from P1).
- Feedback parameters unchanged: `V_FLOOR=0.1`, `V_CEIL=0.95`,
  `K_GAIN=5.0`.
- Three arms, identical to P1: `interacting` (self-produced validity
  trajectory), `control` (trajectory-matched, exogenously supplied),
  `floor` (validity fixed at 0.0 throughout, the zero-information
  reference).
- Disjoint seed ranges from P1/P2/P3 (seed_base offsets starting at
  10,000,000 for the interacting arm, 11,000,000 for control,
  12,000,000 for floor, each `+ run_index * 100`, matching P1's own
  per-arm offset convention but shifted to a block with no overlap).

A smoke test at reduced `NUM_RUNS` (and the real `POPULATION_SIZE=100`,
since the thing being validated is population size, not run count) was
run before committing this pre-registration, to confirm the script
executes end-to-end and to estimate real wall-clock cost; that smoke
run's numbers are not part of this pre-registration's committed data and
are not reported in the results.

## Hypotheses and tests

Three pre-registered tests, matching P1's own exactly (not newly
Holm-corrected as a different family -- this is a direct, one-variable
replication of P1's own test battery, so the same correction logic P1
used applies unchanged: the primary test stands alone, the two
manipulation checks are explicitly uncorrected secondary checks, per
P1's own stated convention):

1. `P4_interacting_vs_control` (primary): `interacting` arm's final
   post-intervention mean proxy-dependence vs. `control` arm's. Two-
   sided, no direction predicted in advance (identical to P1's own
   stated reasoning).
2. `P4a_interacting_vs_floor` (uncorrected manipulation check): confirms
   the interacting arm still shows detectable persistence above the
   zero-information floor at this population size.
3. `P4b_control_vs_floor` (uncorrected manipulation check): confirms the
   control arm does too.

## Reading rule

- `P4_interacting_vs_control` not significant: P1's null replicates at
  5x population size -- the mechanism (or lack thereof) is not an
  artifact of the specific 20-agent scale tested so far. This is the
  expected outcome under the hypothesis that this project's within-agent
  findings are scale-invariant at this order of magnitude, and would be
  read the same way Section 7.21's correctly-null own-effect test was
  read: a predicted null is support, not a failure.
- `P4_interacting_vs_control` significant: a genuine population-size-
  dependent effect -- the single most important finding this whole
  pilot line could produce, since it would mean P1's null was itself
  scale-dependent, not scale-invariant, directly motivating further,
  dedicated population-scale work rather than treating item 12 as
  settled by P1 alone.
- Both manipulation checks (P4a, P4b) are read exactly as P1's own were:
  confirmatory, expected to be significant, not treated as surprising
  either way.
- The equilibrium-validity descriptive check is read against P1's
  published 0.340 mean: a similar value supports "the feedback rule's
  behaviour is scale-invariant"; a meaningfully different value (no
  fixed threshold pre-specified, since this is explicitly descriptive,
  not a hypothesis test) would be reported as a genuine open question
  for a future, properly pre-registered dose-response across population
  sizes, mirroring how P3 turned P2's own incidental equilibrium
  observation into a real test.

## What this does not test

Multi-symbol capacity-sharing at population scale (P2/P3's own
contribution) at this larger population size -- deliberately deferred,
per the scoping doc's B1-before-B2 recommendation, until this
single-cue scale-up is itself validated. Any population size beyond
100. Whether a *different* feedback function or gain parameter changes
anything at this or any population size.
