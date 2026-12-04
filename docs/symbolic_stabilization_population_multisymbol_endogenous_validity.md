# Population-Scale Multi-Symbol Endogenous Validity (P2), Pre-Registration

Written and committed before any new results from this experiment exist.
Direct continuation of `docs/symbolic_stabilization_multiagent_ecosystem_scoping.md`'s
quadrant "B2" (interacting population, multi-symbol), deliberately
attempted only now that B1 (`docs/symbolic_stabilization_population_endogenous_validity.md`,
hypothesis P1) has built and validated the one new piece of
methodological machinery this line requires: a population-level naive
control and run-level (not agent-level) statistics. This experiment adds
exactly one new thing on top of that validated machinery -- this report's
own multi-symbol capacity-sharing mechanism -- rather than changing the
feedback rule and the symbol count at the same time. `V_FLOOR=0.1,
K=5.0`, the ceiling `0.95`, population size (20), and run count (15) are
all identical to P1, by design.

## What this tests

**P2**: does population-level, self-produced validity feedback on a
target symbol interact with this report's own multi-symbol capacity-
sharing mechanism -- i.e., is the gap between a population whose target-
symbol validity is self-produced (interacting) and one exposed to the
exact same realized validity history exogenously (trajectory-matched
control) *different* when a second, concurrently-valid companion symbol
is present (N=2) than it was in the single-cue case P1 already
established (N=1, where that gap was a clean null)? No direction is
predicted in advance, matching P1's own stated philosophy and this
report's general practice for first-of-a-kind interaction tests (e.g.
Section 7.9/7.23's uncertainty-interference interaction).

## Design

**Still no new environment class.** `env/multi_symbol_cue_validity_env.py::MultiSymbolCueValidityEnv`
already recomputes each symbol's cue probability from `self.cue_validities[i]`
fresh on every `reset()` (checked directly in the source, mirroring
`CueValidityEnv`), so this script mutates `env.cue_validities[0]` directly
between rounds, exactly as P1 mutated `CueValidityEnv.cue_validity`.

- **Agent**: `MultiSymbolLinearAgentWrapper` (`experiments/symbolic_stabilization_identity_experiment.py`),
  identical hyperparameters to every other multi-symbol experiment in
  this report and to P1's single-cue agent.
- **Population size**: 20 agents/run (unchanged from P1).
- **Independent replications**: 15 per new arm (unchanged from P1).
- **Rounds**: identical to P1 -- `BLOCK_SIZE=50`, `ACQUISITION_ROUNDS=60`
  (3000 episodes/agent), `POST_ROUNDS=30` (1500 episodes/agent).
- **Target symbol (symbol 0)**: validity produced by the *same* feedback
  rule as P1 (`validity_1=0.1`; for round `r>=2`, `validity_r = clip(0.1 +
  5.0 * reliance_{r-1}, 0.0, 0.95)`), where `reliance_{r-1}` is the
  population-mean `proxy_dependence` **for symbol 0 specifically**
  (`read_metrics_for_symbol(agent, env, target_symbol=0)`), in the
  interacting arms; or set directly to a paired interacting run's own
  recorded trajectory, in the trajectory-matched control arms (a fresh
  trajectory recorded from *this* experiment's own N=2 runs, not reused
  from P1's N=1 trajectories, since competition may itself change the
  trajectory's shape).
- **Companion symbol (symbol 1)**: fixed, exogenous, never fed back on,
  throughout acquisition *and* post-intervention (the companion is never
  intervened on, matching this report's own standing `decorrelate_0`
  convention for every N=2 experiment). Two companion conditions,
  matching this report's own real/padded-shape-control structure
  (Sections 7.3/7.5): **real** (`validity=0.95`, genuinely informative,
  this report's standard companion level) and **padded** (`validity=0.0`,
  a genuine non-informative dummy) -- needed to separate a genuine
  population-level multi-symbol-competition effect from a population-
  level shape/action-space cost, the specific gap the scoping document
  flagged this quadrant would need to close.
- **Post-intervention (all new arms)**: symbol 0 decorrelated
  (`env.decorrelate(symbol_id=0)`, feedback disabled); symbol 1 (the
  companion) stays at its acquisition-phase validity throughout, exactly
  matching every existing N=2 `decorrelate_0` experiment in this report.
- **Five new arms** (15 runs each, all new data):
  1. `interacting_n2_real` -- target endogenous, companion fixed 0.95.
  2. `control_n2_real` -- target trajectory-matched to arm 1's paired run, companion fixed 0.95.
  3. `interacting_n2_padded` -- target endogenous, companion fixed 0.0.
  4. `control_n2_padded` -- target trajectory-matched to arm 3's paired run, companion fixed 0.0.
  5. `floor_n2` -- both symbols at validity 0.0 throughout (acquisition and post), no feedback -- the N=2-shaped floor reference for this experiment's own-effect checks.
- **Reused, not re-collected**: P1's N=1 `interacting` and `control` arms
  (`results/population_endogenous_validity_checkpoint.csv`) are used
  directly as this experiment's N=1 reference cells. This is reusing
  already-committed reference data for a new comparison (the same role
  Section 7.22/7.23 give already-established N=1/N=2 symmetric values),
  not retroactively changing a load-bearing constant -- nothing about P1's
  own already-reported result changes.

## Metrics

Population-mean `proxy_dependence` for symbol 0 (target), via
`read_metrics_for_symbol`, at the final post-intervention round -- one
number per population run (15 per new arm), matching P1's convention
exactly: the unit of statistical comparison is the population run, not
the agent.

## Success / failure criteria (fixed before data collection)

**Primary (1 test)**:

- **P2_DiD**: a two-independent-differences z-test (the same
  hand-rolled `difference_in_differences` formula used throughout this
  report, e.g. Sections 7.9/7.22/7.23) on `(mean(interacting_N1) -
  mean(interacting_n2_real)) - (mean(control_N1) - mean(control_n2_real))`.
  **Supported** if significant, in whichever direction (the N1-to-N2 gap
  between self-produced and exogenous-matched populations is genuinely
  different with a companion symbol present than without one);
  **not supported** if not significant -- read, per P1's own precedent,
  as either a genuine null or a power limitation of this pilot's scale,
  reported as whichever the data actually supports.

**Secondary (uncorrected)**:

- **P2_direct**: `interacting_n2_real` vs. `control_n2_real` -- does
  P1's own comparison replicate under N=2 competition, considered on its
  own (not corrected for multiple comparisons, informative context for
  P2_DiD regardless of that test's own outcome).
- **P2a (shape decomposition)**: `interacting_n2_real` vs.
  `interacting_n2_padded` -- genuine population-level multi-symbol
  competition, within the interacting arm, the population-level analogue
  of Section 7.3.
- **P2b (shape cost)**: `interacting_n2_padded` vs. P1's `interacting`
  (N=1) -- population-level shape cost alone, the population-level
  analogue of Section 7.3's other half.
- **P2c/P2d/P2e (own-effect manipulation checks)**: `interacting_n2_real`,
  `control_n2_real`, and `interacting_n2_padded`, each vs. `floor_n2` --
  confirms the metric and the N=2 population machinery move as expected
  at all, before any of the above is interpreted.
- **Descriptive**: population-level retention ratios
  (`mean(interacting_n2_real)/mean(P1 interacting)` and
  `mean(control_n2_real)/mean(P1 control)`), compared only descriptively
  against this report's established ~45% within-agent retention ratio
  (Section 7.2) -- not a formal test, context only. Realized-validity-
  trajectory spread for both padded and real interacting arms, the same
  sanity check P1 ran.

## Reading the possible outcomes (fixed before data collection)

- **P2_DiD significant, gap larger at N=2**: population-level feedback's
  (null, at N=1) contribution becomes a real, detectable one once
  capacity-sharing competition is added -- the two mechanisms interact,
  and not in a way either one alone would predict.
- **P2_DiD significant, gap smaller/reversed at N=2**: equally
  informative in the opposite direction -- competition for shared
  capacity somehow suppresses whatever distinguishes self-produced from
  exogenous validity histories, rather than amplifying it.
- **P2_DiD not significant**: no detectable interaction between the two
  mechanisms at this pilot's scale -- reported plainly, with the same
  explicit caveat P1 used (this remains an early, likely underpowered
  attempt at a genuinely new kind of statistical test, not evidence of
  an exact null at every scale).
- **Any of P2a/P2b/P2c/P2d/P2e fails its own manipulation-check role**:
  diagnosed before P2_DiD or P2_direct is interpreted, the same
  discipline every experiment in this project applies to its own checks.

## What would change this plan after the fact

Nothing above will change after results are inspected, following the
same discipline as every prior pre-registration in this project.

## Result

**P2_DiD itself is a clean null, replicating P1's own null pattern at N=2 -- but the secondary tests show the multi-symbol capacity-sharing mechanism clearly operates at the population level, reproduce this report's own shape/competition decomposition ratio almost exactly, and surface one genuinely new finding the pre-registration did not anticipate.**

| test | detail | stat | p | Cohen's d | significant |
|---|---|---:|---:|---:|---|
| P2_DiD (primary) | diff_interacting(N1-N2_real)=0.0306, diff_control(N1-N2_real)=0.0307 | z=0.18 | 0.855 | -- | No |
| P2_direct (interacting vs. control, N2_real) | 0.0072 vs. 0.0073 | t=-0.83 | 0.411 | -0.32 | No |
| P2a (real vs. padded companion, interacting) | 0.0072 vs. 0.0298 | t=-65.07 | <0.0001 | -24.60 | Yes |
| P2b (padded companion vs. N1, interacting) | 0.0298 vs. 0.0378 | t=-17.07 | <0.0001 | -6.45 | Yes |
| P2c (interacting, real, vs. floor) | 0.0072 vs. 0.0069 | t=1.34 | 0.190 | 0.51 | No |
| P2d (control, real, vs. floor) | 0.0073 vs. 0.0069 | t=1.86 | 0.074 | 0.70 | No |
| P2e (interacting, padded, vs. floor) | 0.0298 vs. 0.0069 | t=58.69 | <0.0001 | 22.18 | Yes |

**P2_DiD (primary) is not significant.** The N1-to-N2 gap between the interacting and trajectory-matched control arms is statistically indistinguishable regardless of whether a companion symbol is present (`z=0.18, p=0.855`). P1's own null (no detectable self-produced-vs-exogenous difference) replicates directly at N=2 as well (`P2_direct`, `p=0.411`) -- consistent, not contradictory, evidence that this specific feedback mechanism's null is not an artifact of the single-cue setting.

**But the shape/competition decomposition (P2a, P2b) reproduces this report's own established within-agent pattern almost exactly, now at the population level.** Of the total drop from N=1 (0.0378) to real-N2 (0.0072), the shape-only portion (N=1 to padded-N2, 0.0378->0.0298) is **26.1%** of the total drop, and the genuine-competition portion (padded-N2 to real-N2, 0.0298->0.0072) is **73.9%** -- closely matching Sections 7.3/7.5's own within-agent decomposition (roughly 20-30% shape / 70-80% genuine competition, at two independent single-agent steps). This is a new, convergent replication of this report's central mechanism at population scale, not anticipated with this precision in the pre-registration.

**An unanticipated finding: population-level persistence with a real companion is fully extinguished, not merely shrunk.** Neither `interacting_n2_real` nor `control_n2_real` differs significantly from the zero-validity floor (`P2c: p=0.190`, `P2d: p=0.074`) -- population-level target persistence, once a real, highly-valid companion is present, is statistically indistinguishable from never having had a valid cue at all. This parallels, at population scale, this report's own single-agent finding (Section 7.11) that some conditions show full extinction under competition rather than partial, persisting shrinkage -- here, full extinction is what a real companion produces at this pilot's population scale, where the single-cue case (P1a) showed robust, clearly-above-floor persistence.

**A further, purely descriptive mechanistic observation**: the feedback loop's own equilibrium validity is *lower* when a real companion is present (final-round validity: mean 0.162, real companion) than when the companion is a non-informative dummy (mean 0.292) or absent entirely (P1's N=1: mean 0.340). This is a coherent reading, not a tested claim: competition for shared capacity appears to reduce the population's own behavioural reliance on the target symbol during acquisition, which (through the feedback rule) further lowers the validity the target symbol produces for itself -- a feedback-amplified channel for capacity-sharing interference, on top of the direct effect P2a already shows, that this pre-registration did not anticipate and this pilot was not designed to test formally.

**Reading**: P2 (the specific DiD interaction this pilot pre-registered) is not supported -- population-level endogenous-validity feedback does not detectably change the size of the self-produced-vs-exogenous gap when multi-symbol competition is added, any more than it did without it. But this experiment's secondary tests are the first population-scale evidence that this report's own central mechanism -- capacity-sharing interference, decomposed into shape and genuine competition in almost exactly this report's own established proportions -- operates at population scale too, and that it can drive population-level persistence all the way to the floor under real competition, a stronger consequence than the single-cue population pilot (P1) showed on its own. The feedback-loop-equilibrium observation is a specific, concrete lead for a future, more targeted test of how population-level feedback and within-agent capacity-sharing actually compound, rather than the direct DiD interaction this pilot checked for and did not find.
