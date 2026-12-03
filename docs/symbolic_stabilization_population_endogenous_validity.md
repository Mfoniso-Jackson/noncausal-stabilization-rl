# Population-Scale Endogenous Validity: A Minimal Interacting-Population Pilot (P1), Pre-Registration

Written and committed before any results from this experiment exist.
Direct continuation of `docs/symbolic_stabilization_multiagent_ecosystem_scoping.md`,
which recommended this design (quadrant "B1": interacting population,
single-cue) as the right next tractable step toward
`docs/research_report.md` Section 13.1's own already-sketched
ecosystem-scale question, deliberately before layering this report's
multi-symbol capacity-sharing mechanism on top. This is a genuinely new
experimental line, not an extension of the S-numbered multi-symbol
hypotheses or the companion report's H-numbered single-agent hypotheses;
its hypothesis is labeled **P1** ("population") to keep it clearly
distinct.

## What this tests

Section 13.1 names "endogenous cue validity" as the core new assumption
population scale introduces: a cue may be informative only *because*
enough agents act on it, with its validity drifting as a function of the
population's own aggregate reliance on it, a feedback loop this
project's entire existing `CueValidityEnv`/`MultiSymbolCueValidityEnv`
design (fixed `cue_validity`, set once per condition) cannot represent.

**P1**: a population whose acquisition-phase cue validity is produced by
that same population's own aggregate behaviour (via a feedback loop)
shows a different magnitude of post-decorrelation, population-level
cue-dependence than a population exposed to the exact same *realized*
validity trajectory supplied exogenously (not self-produced). No
direction is predicted in advance -- the feedback loop could plausibly
either amplify persistence (a population that "earned" its own high-
validity history might be more committed to it) or dampen it (if the
loop also makes population-level reliance less stable, less uniformly
acquired across agents, or more exposed to within-acquisition reversals
than a fixed trajectory would be). Finding out which, if either, is the
entire point of this pilot.

## Design

**No new environment class.** `env/cue_validity_env.py::CueValidityEnv`
already recomputes its cue probabilities from `self.cue_validity` fresh
on every `reset()` (checked directly in the source), so mutating an
existing instance's `.cue_validity` attribute between rounds takes effect
from the next episode onward with zero changes to that file. Every new
mechanism below lives in the experiment script's own population-level
orchestration (the round loop, the feedback function, the trajectory-
matched control, and the correlated-units statistics) -- exactly the one
new source of methodological risk the scoping document asked to isolate,
with the per-agent environment mechanics completely unchanged and
already fully validated by this project's existing single-agent work.

- **Agent**: `LinearAgentWrapper` (`orthogonal=False`), identical to the
  wrapper already used throughout `experiments/cue_validity_proxy_dependence_experiment.py`
  and every later single-cue script -- same `DQNAgent` hyperparameters
  (`lr=0.015, gamma=0.95, replay_size=8000, batch_size=32,
  target_update=50, train_frequency=4`), same probe convention
  (`probe_q_values`/`read_metrics`, reused unmodified). No architecture
  variation; isolating the population mechanism, not re-opening the
  architecture-generalization question.
- **Population size**: 20 agents per population run. Deliberately at the
  small end of the scoping document's suggested order-10-1000 range,
  because this is explicitly a first validation of brand-new machinery
  (the control design and the correlated-units statistics), not yet a
  claim about how the effect scales with population size. Scaling up
  population size is a natural, separate follow-up once this pilot's
  machinery is confirmed to behave sensibly.
- **Independent replications**: 15 per condition, matching this
  project's own standing convention for the unit of statistical
  comparison -- but here that unit is one entire **population run** (20
  coupled agents), not one agent, per the scoping document's own
  correction to the naive approach.
- **Rounds**: `BLOCK_SIZE=50` episodes/agent/round (reusing the existing
  block-size convention unchanged). `ACQUISITION_ROUNDS=60` (3000
  episodes/agent total, exactly matching the companion report's
  acquisition budget) and `POST_ROUNDS=30` (1500 episodes/agent total,
  exactly matching its intervention budget) -- population size is the
  only thing scaled up relative to every existing single-agent
  experiment; per-agent episode budgets are held identical for
  comparability. Epsilon anneals continuously across acquisition rounds
  (1.0 to 0.04, matching the existing schedule exactly) and is held fixed
  at 0.04 throughout the post-intervention rounds.
- **Feedback rule (acquisition rounds only, interacting arm)**: round 1's
  validity is seeded at `V_FLOOR=0.1` (needed to bootstrap the loop,
  since an untrained population's round-1 reliance is necessarily near
  zero). For round `r>=2`: `validity_r = clip(V_FLOOR + K * reliance_{r-1},
  0.0, 0.95)`, where `reliance_{r-1}` is the population-mean
  `proxy_dependence` (this project's own established metric, via the
  existing `read_metrics` probe, probed at round `r-1`'s own validity
  value) measured across all 20 agents at the end of round `r-1`.
  `K=5.0`. These constants are chosen, and stated here, from the scale of
  already-committed `acquisition_proxy_dependence` values in this
  project's existing data (`cue_validity_proxy_dependence_summaries.csv`:
  roughly 0.09 at validity 0.5, 0.16 at validity 0.95) -- `K=5` and
  `V_FLOOR=0.1` put a reliance in that already-observed range on a
  trajectory toward the project's own established "high validity" level
  (0.95) without being pinned there immediately, and were fixed before
  this script was run, not tuned to produce a particular trajectory
  shape. `0.95`, not `1.0`, is the ceiling, matching this project's own
  standing convention for "high validity."
- **Post-intervention (all arms)**: cue validity forced to `0.0`
  (decorrelate) for all 30 post rounds, identically; the feedback
  mechanism is disabled in this phase in every arm -- "intervention"
  means the cue stops carrying information, full stop, exactly as in
  every single-agent experiment in both reports.
- **Three arms:**
  1. **Interacting** (15 runs): validity produced by the feedback rule
     above, acquisition only.
  2. **Trajectory-matched naive control** (15 runs, one paired to each
     interacting run): a fresh, independently-seeded population of 20
     agents whose round-`r` validity (`r=1..60`) is set directly to the
     *paired interacting run's own recorded* `validity_r` -- the same
     realized numbers, replayed exogenously, identical across every
     agent in this control population and never recomputed from this
     population's own behaviour. This isolates whether the loop closing
     on *this population's own* behaviour contributes anything beyond
     mere exposure to a trajectory of that shape.
  3. **Zero-validity floor** (15 runs, manipulation check only): ordinary
     `cue_validity=0.0` throughout both acquisition and post-intervention,
     no feedback, no population coupling at all -- the standard floor
     reference this project uses everywhere else.

## Metrics

Population-mean `proxy_dependence` (mean across all 20 agents in a run,
via the existing, unmodified probe) at the final post-intervention round
(round 30) -- **one number per population run**, which is the unit of
statistical comparison (15 per arm), not one number per agent. This is
the specific correction the scoping document flagged as necessary: agents
within an interacting-arm population run are not independent of each
other, so they cannot be treated as 20 separate statistical replicates.
Population-mean final-acquisition-round `proxy_dependence` and the
realized validity trajectory (per round, per interacting run) are also
recorded, for the manipulation checks and a descriptive sanity check.

## Success / failure criteria (fixed before data collection)

**Primary (1 test, no correction needed beyond stating the family
explicitly, per this project's own convention for single-test primary
families, e.g. Section 7.10)**:

- **P1**: two-sided comparison (`analysis/stats.py::compare_groups`,
  `cohens_d`) of final-post-intervention-round population-mean
  `proxy_dependence`, interacting arm (15 runs) vs. trajectory-matched
  naive control arm (15 runs). **Supported** if significant, in whichever
  direction; **not supported** if not significant -- read as either a
  genuine null (the feedback loop contributes nothing beyond exposure to
  a similarly-shaped trajectory) or a power limitation of this pilot's
  scale (this project's very first population-level statistical test,
  with no prior effect-size estimate to size it against, unlike every
  single-agent hypothesis in this project), and will be reported
  honestly as whichever of those two readings the data actually
  supports, not assumed in advance.

**Secondary (uncorrected manipulation/sanity checks):**

- **P1a**: interacting arm vs. zero-validity floor (own-effect check --
  confirms the metric and the population machinery move as expected at
  all, the population-level analogue of every single-agent own-effect
  check in this project).
- **P1b**: trajectory-matched control arm vs. zero-validity floor
  (confirms the control arm *also* shows persistence from its exposure
  to a similarly-shaped, often substantially-valid trajectory -- expected
  if trajectory shape alone matters at all, and a check that the control
  is a meaningful comparison rather than a disguised second floor).
- **Descriptive**: spread (min/mean/max) of final-acquisition-round
  realized validity across the 15 interacting runs -- confirms the
  feedback loop produces real, non-degenerate variation (not always
  immediately pinned at the floor or the ceiling) before its downstream
  comparison is interpreted.

## Reading the possible outcomes (fixed before data collection)

- **P1 significant, interacting > control**: the feedback loop itself
  amplifies persistence beyond what exposure to the same validity
  history alone would produce -- a real, population-specific
  contribution to non-causal stabilization, and the first evidence in
  this project's entire history that something happens at population
  scale beyond a straightforward sum of independent single-agent
  effects.
- **P1 significant, interacting < control**: the feedback loop dampens
  persistence relative to the same exogenous history -- equally
  informative, in the opposite direction, and worth a mechanistic
  account of why (e.g. a self-produced trajectory could be less uniform
  across agents within the population than an identical exogenous one).
- **P1 not significant**: no detectable population-specific contribution
  at this pilot's scale (20 agents, 15 runs) -- reported plainly as a
  null, with an explicit caveat that this is an underpowered first
  attempt at a new kind of statistical test, not evidence the effect is
  exactly zero at any scale.
- **P1a or P1b fails its own manipulation check**: would need diagnosis
  before interpreting P1 at all, the same discipline every other
  experiment in this project applies to its own manipulation checks.

## What would change this plan after the fact

Nothing above will change after results are inspected, following the
same discipline as every prior pre-registration in this project.

## Result

**The machinery works cleanly (both manipulation checks are large and decisive), and the primary test is a clean null: P1 is not supported at this pilot's scale.**

| test | group A mean | group B mean | t | p | Cohen's d | significant |
|---|---:|---:|---:|---:|---:|---|
| P1 (interacting vs. trajectory-matched control) | 0.0378 | 0.0380 | -0.48 | 0.635 | -0.18 | No |
| P1a (interacting vs. zero-validity floor) | 0.0378 | 0.0077 | 63.31 | <0.0001 | 23.93 | Yes |
| P1b (control vs. zero-validity floor) | 0.0380 | 0.0077 | 65.50 | <0.0001 | 24.76 | Yes |

**The population machinery itself is validated.** Both manipulation checks are enormous and unambiguous (d=23.9, d=24.8) -- a population that experienced a real validity history (whether self-produced or exogenously replayed) shows dramatically more post-decorrelation population-level cue-dependence than a population that never had any valid cue at all. The round-based training loop, the feedback function, the trajectory-matched control, and the run-level (not agent-level) statistics all behave exactly as intended.

**The primary test (P1) finds no detectable difference between interacting and trajectory-matched control.** The two arms' final-post-intervention population means (0.0378 vs. 0.0380) are nearly identical, `p=0.635`, `d=-0.18` -- far from significant. Per this pre-registration's own fixed reading, this is reported as a clean null: at 20 agents/run and 15 independent runs, exposure to a self-produced validity history produces no detectable extra (or reduced) persistence relative to exposure to the exact same realized history supplied exogenously.

**A relevant descriptive finding, not anticipated in the pre-registration**: the feedback loop converges to a narrow, consistent final-acquisition-round validity across all 15 interacting runs (min=0.325, mean=0.340, max=0.355) -- not the widely divergent trajectories the "no direction predicted in advance" framing implicitly left room for. With `V_FLOOR=0.1, K=5.0`, this population-feedback rule has an apparent fixed point near reliance ~0.048 (validity ≈ 0.1 + 5*0.048 ≈ 0.34), reached similarly regardless of the run's own random seed. This matters for how to read the null: it is not just a matter of this pilot's statistical power being low in the abstract -- the *specific* mechanism this design could have detected (a self-produced trajectory differing in some run-to-run-variable way from an exogenously-matched one) had comparatively little room to operate, because the self-produced trajectories themselves vary little from run to run at this parameterization. A design that pushed the loop away from this apparent fixed point (a different `K`/`V_FLOOR`, or a feedback rule with more path-dependence) might be a more informative test of the same question than simply adding more runs at these same settings.

**Reading**: P1 is not supported. This is read as a genuine (if narrow) null for this specific pilot's parameterization, not a power failure in the generic sense -- the manipulation checks show the experiment had ample power to detect large effects, and the realized-trajectory convergence shows *why* this particular comparison had less to find than a wider range of self-produced trajectories might have offered. The core deliverable of this pilot was the machinery -- the population-level naive control and the correlated-units (run-level) statistics the scoping document flagged as this project's hardest open methodological question -- and that machinery is now built, validated by its own manipulation checks, and available for a follow-up that varies the feedback rule's parameters before concluding anything stronger about endogenous validity's population-level consequences.
