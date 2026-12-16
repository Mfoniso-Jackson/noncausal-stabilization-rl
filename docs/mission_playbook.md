# Mission Playbook

A living orientation document for anyone (or any session) picking up
this project cold. It answers three questions fast: why does this
project exist, what is the standing discipline that governs every
change to it, and what is actually left to do, in priority order. It is
not a substitute for the two reports themselves -- it is the map that
tells you which page to open.

Update this file whenever a Future Research item is closed or a new one
is opened, in the same commit as the result. Treat it the way the
reports' own Future Research sections are treated: a living record, not
a one-time writeup.

For the bigger picture this roadmap is walking toward -- where the
project is headed over a longer horizon and why it matters beyond this
repository -- see `docs/vision_playbook.md`. That document changes
rarely; this one changes often.

For how a roadmap item actually moves from idea to merged result --
lifecycle states, sizing and scheduling a run, session/container
continuity, and a live status board of every item's current state --
see `docs/project_management_playbook.md`.

## 1. Mission

**The question**: under what conditions does a reinforcement learning
agent develop a *persistent* behavioural dependence on a cue that
predicts reward without causing it, and does that dependence survive an
intervention that invalidates the cue? This was posed as a formal
research directive with six research questions (RQ1-RQ6, see
`docs/symbolic_stabilization_audit.md` Section 5 for the original
framing and a dated status table):

- **RQ1** (emergence): does the dependence appear at all, and under
  what representations?
- **RQ2** (stabilization/persistence): does it survive an intervention
  that removes the cue's predictive value?
- **RQ3** (uncertainty): does environmental outcome uncertainty make it
  worse?
- **RQ4** (symbolic representation): is there an observable mechanism
  tied to explicit symbolic structure specifically?
- **RQ5** (revision): can an agent revise the dependence, forced or
  spontaneous?
- **RQ6** (generalization): does it generalize across environments and
  architectures?
- (A later, broader motivation, not itself an RQ: does anything like
  this *emerge* at population/ecosystem scale, among many interacting
  agents, rather than only within one agent? See Section 3's ecosystem
  row below.)

**Why it matters beyond this gridworld** (see `docs/symbolic_stabilization_report.md`
Section 13 for the full argument): this is a small, fully-instrumented,
falsifiable model of a reliability problem that already exists at
production scale -- a feature that quietly stopped being predictive
after a distribution shift, a reward-hacking shortcut that looks fixed
after one patch-and-retrain cycle but is really a slow transient, an
"unlearned" association that one evaluation metric says is gone while
another says it is not. The transferable contribution is as much the
measurement discipline (Section 2 below) as any specific number.

**The two deliverables**:

| Report | Scope | Status |
|---|---|---|
| `docs/research_report.md` ("Non-Causal Stabilization in RL") | Single cue, single agent. Answers RQ1/RQ2/RQ3/RQ6 for the single-cue case. | Stable; a backlog of smaller extensions remains (Section 3 below), none in progress. |
| `docs/symbolic_stabilization_report.md` ("Symbolic Stabilization...") | Multiple concurrently-valid symbols, one agent: does persistence on one symbol depend on how many others are competing for the same capacity? Also carries this project's deepest mechanistic work (the optimizer-isolation chain) and its only population-scale attempts. | Active; most Future Research items attempted, several fully closed, a handful of specific threads still open (Section 3 below). |

`README.md` is the entry point for a human reader (key findings table,
how to run things, what's already known to be broken in older pipeline
families). This playbook is the entry point for continuing the work.

## 2. Standing Discipline

Every session continuing this project follows the same house style.
Deviating from any of these is a bigger decision than it looks and
should not happen silently.

1. **Pre-register before collecting data.** A new `docs/<name>.md` file
   states what is being tested, the exact design, the metrics, and the
   success/failure criteria -- committed (ideally pushed) *before* the
   experiment script runs. Nothing in that file changes after results
   are inspected; the file gets a `## Result` section appended, not
   edited.
2. **Naive controls, not just a decorrelate arm.** Every intervention
   effect is compared against a freshly-initialized agent trained from
   scratch in the already-decorrelated environment, budget-matched to
   the decorrelate arm's post-intervention length. This is what
   separates "the agent still depends on the cue" from "any agent would
   show this much residual signal by chance."
3. **Holm-Bonferroni within each experiment's own pre-registered
   family**, not across the project as a whole (`docs/multiple_comparison_correction.md`).
   An experiment's Statistical Analysis table row in each report states
   its family size and whether every member survived correction.
   Manipulation/sanity checks are explicitly uncorrected and labeled as
   such -- they are not part of the hypothesis-test family.
4. **Report nulls, near-misses, and confounds honestly, as findings.**
   A marginal result (e.g. S17's p=0.0574) is reported as "suggestive,
   not decisive," not rounded up. A measurement confound (e.g. the
   attention-architecture's weight-tying leak, Section 7.13) is
   diagnosed and fixed in the open, not quietly patched. A clean null
   (e.g. the population pilots' P1/P2) is reported as genuinely
   informative, not as a failure to hide.
5. **When a result is ambiguous specifically because of low power, the
   fix is to rerun it with more seeds, not to argue about the existing
   data.** Precedent: Section 7.9's absolute/proportional ambiguity was
   resolved by Section 7.23/S20 rerunning all compared cells fresh at
   40 seeds (not topping up the old 15). S17's near-miss was resolved
   the same way by S22 (Section 7.26). Reuse this pattern; don't invent
   a new one.
6. **Checkpoint long-running experiments per (condition, arm, seed).**
   Anything expected to run more than a couple of minutes should append
   completed rows to a `results/*_checkpoint.csv` as it goes and skip
   already-completed keys on restart. This is what makes a 20+ minute
   background run safe to interrupt and safe to resume.
7. **Git workflow**: branch per experiment. Commit and push the
   pre-registration doc + experiment script *as soon as they exist*,
   before or during the run (this is also what satisfies a
   commit-untracked-files hook honestly without merging incomplete data
   to `main`). Once the run finishes, fold results into a second commit
   on the same branch (checkpoint/criteria/report files + the
   manuscript edits below), run the test suite, then merge to `main`
   and push. Delete the local feature branch after merging; deleting
   the remote branch may 403 under this environment's proxy -- that is
   harmless once the branch is merged, not something to work around.
8. **Folding a result into a report** touches, as relevant: a new
   `### 7.N` subsection narrating the result in the report's own voice;
   a new row in the Statistical Analysis table (Section 8); the
   relevant Future Research item, struck through with `~~...~~` and a
   **Done**/**Attempted** annotation; the Limitations section, if the
   result changes what a limitation bullet claims; and, only for
   results significant enough to change the report's own self-summary,
   the Abstract and/or Conclusion. Not every result earns an
   Abstract/Conclusion edit -- use judgment about how load-bearing the
   finding is to the report's headline claims.
9. **Run `pytest tests/ -q` before every merge to `main`.** Nothing in
   this project has its own CLAUDE.md with additional working-practice
   rules; this playbook plus the two reports' own internal conventions
   are the whole of the house style.

## 3. Prioritized Roadmap

Ordered by a rough cost/novelty-vs-payoff judgment, not by report. Each
item names where it is currently discussed and what specifically is
still missing. This list should shrink over time -- move an item to
"Closed" (with a one-line pointer to the section that closed it) rather
than deleting it, so the roadmap stays a record of coverage, not just
of backlog.

### Tier 1 -- cheap, reuses already-validated machinery, no new methodological risk

All three items originally listed here are closed; see Closed, below.
Nothing is currently queued at this tier.

### Tier 2 -- moderate novelty, clear next step, builds directly on a validated result

(none currently open -- item 14 closed, see Closed below)

### Tier 3 -- bigger investment; new infrastructure or validation needed before the real question is even testable

9. **Capacity-sharing interference on an on-policy algorithm that
   actually shows a real single-symbol effect** (Future Research item
   3). **Attempted: `docs/symbolic_stabilization_report.md` Sections
   7.30-7.34, testing S26, its padded-shape-control follow-up, an N=3
   extension, a per-weight trajectory inspection, and a hidden-layer/
   actor-head locus test.** With the confirmed `gae_lambda=0.0`
   baseline (Section 7.16) applied to the multi-symbol design, N1
   replicates cleanly and N2/N3 are also significant -- but the
   interference comparison moves in an unprecedented *growing*, not
   shrinking, direction (N=1: 0.0091, N=2: 0.0322, N=3: 0.0574), a
   pattern no other tested architecture shows. Initially flagged as
   likely a measurement-scale artifact, a padded shape control
   (`cue_validities=[0.95, 0.0]`, mirroring Section 7.3) **reversed
   that flag**: shape explains only a minority of each arm's
   inflation (10.7% decorrelate, 32.0% naive); the majority (89.3%,
   68.0%) requires the companion to be genuinely informative -- the
   same minority-shape/majority-genuine structure every prior shape
   decomposition in this report found, just in the opposite
   (growing, not shrinking) direction. **A further N=3 extension
   confirms this is a genuine, continuing three-point dose-response**
   (both tests significant, holm p=0.0282/0.000038), not an isolated
   N=2 anomaly, decelerating proportionally (3.54x then 1.79x) but not
   absolutely. **The "is this real" question is resolved: yes,
   substantially genuine and dose-graded, not primarily shape.** Two
   further probes then tested *how*: a per-weight trajectory
   inspection (adapting S23's instrumentation to PPO's hidden layer)
   found **no significant localization** to the input weight column
   (holm p=0.616/0.616/0.417 across checkpoints 5/15/30, though d
   grows 0.206 to 0.394), and a follow-up splitting hidden-layer
   amplification from actor-head weighting found **neither locus
   supports the hypothesis** -- the hidden-delta family is entirely
   non-significant, and the actor-head family is significant at block
   30 (holm p=0.0098) but in the *opposite* direction (N=1 grows more
   than N=3). Three consecutive probes (input weight, hidden
   activation, actor-head weight) now rule out "some component's
   magnitude grows bigger at higher N" as the explanation. **A final
   locus test found the mechanism:** the critic shows no difference
   between N=1 and N=3 at any checkpoint (holm p=1.0 throughout), but
   PPO's raw, pre-normalization advantage-batch standard deviation is
   significantly *smaller* at N=3 at every checkpoint (holm p<0.0001,
   d=-2.5 to -4.8) -- since PPO divides advantages by this quantity
   before applying them as the update weight, a smaller raw std
   mechanically amplifies the same underlying signal into a bigger
   update at higher N. **The "why" question is resolved: this is
   PPO's own advantage-normalization step, absent from every other
   architecture tested in this report, not anything learned in the
   weights or the critic.** What remains open: why the raw advantage
   std is smaller at higher N in the first place, and whether the
   clipped-surrogate ratio or entropy bonus (neither instrumented)
   play any further role -- lower priority, since the headline
   mechanism is now identified.

10. ~~**A third, structurally distinct environment** (continuous control,
    or a different reward topology) (Section 13.2 item 2), to test
    cross-environment replication's generality beyond the two
    gridworld-style environments used so far.~~ **Done, see Closed
    below.** Both halves complete: the reward-topology half
    (`env/multi_step_causal_env.py`, two temporally-separated,
    partial-credit causal checkpoints per episode) and the
    continuous-control half (`env/continuous_control_cue_env.py` + new
    `agents/continuous_policy_agent.py`, a fully continuous state/
    action/reward representation with a new Gaussian-policy agent
    family) both replicate own-effect and standard-direction
    (shrinking) interference cleanly. The PPO growth anomaly does not
    generalize to either -- it is unique to that one algorithm/
    hyperparameter combination across every environment and agent
    architecture this research program has tested it against.
11. ~~**A systematic PPO hyperparameter sweep** (learning rate, clip
    range, GAE lambda, entropy coefficient) (Section 13.2 item 5),
    beyond the single default configuration and one capacity axis
    already tested.~~ **Done, see Closed below.** All four
    hyperparameters tested; three ruled out, one (GAE lambda=0.0)
    confirmed as a genuine, non-null baseline -- feeding directly into
    item 9's unblocking above.
12. **The true population/ecosystem-scale claim.** Both single-agent
    reports' original motivating question -- emergence among
    potentially billions of interacting agents -- remains untested
    beyond two small (20-agent) pilots that validated new statistical
    machinery (run-level, not agent-level, statistics; a population-
    level naive control) but found clean nulls on their specific
    primary comparisons. `docs/symbolic_stabilization_multiagent_ecosystem_scoping.md`
    scopes this properly: it is "a separate, much larger research
    program," not a natural next increment. Treat any further
    population-scale work as a deliberate decision to open that
    program, not a quick follow-up. **Opened deliberately (user
    decision).** First move, P4 (`docs/symbolic_stabilization_population_scaleup_endogenous_validity.md`):
    a 5x population-size scale-up of P1 (20->100 agents/run), one
    variable changed, everything else held identical. Result: clean
    scale-invariance -- primary test non-significant (p=0.807,
    d=-0.093, the predicted/supported outcome), manipulation checks
    still large and significant, and the equilibrium-validity mean
    (0.3401) nearly identical to P1's own (0.3400) at 1/5 the
    population size. **Second move, P5** (`docs/symbolic_stabilization_population_scaleup_equilibrium_validity_dose_response.md`):
    P4 only scale-tested the companion report's single-cue mechanism;
    P5 applies the identical one-variable-changed logic to this
    report's own equilibrium-validity dose-response (P3) instead.
    Result: replicates cleanly at 5x scale, all three consecutive
    pairs significant (Cohen's d 13.2-20.2, larger than P3's own
    5.1-12.9 -- tighter statistics from averaging over more agents per
    run, not a changed effect), replication check within 0.0012 of
    P3's published means on every condition. Both of this project's
    population-level findings now have an independent scale-invariance
    check. **Third move, P6** (`docs/symbolic_stabilization_population_scaleup500_equilibrium_validity_dose_response.md`):
    a further 5x scale-up of P5 (100->500 agents/run) of P3's design,
    plus a new pre-registered F-test comparing P6's own variance at
    N=500 against P5's published variance at N=100, against the 1/N-
    scaling null -- the third data point needed to actually test, not
    just eyeball, the mean-field/convergence argument item 15 names.
    Primary dose-response replicates a third time (Cohen's d 43.5-52.8,
    larger still than P5's 13.2-20.2; means within 0.0025 of P3's). The
    variance-scaling test is consistent with 1/N scaling -- no
    condition rejects after Holm correction -- giving three population
    sizes (20, 100, 500) now consistent with convergence toward an
    infinite-population limit: real evidence for, not proof of, the
    mean-field argument. (Caught and fixed a bug in the first pass at
    this analysis before folding it in: the predicted-ratio formula
    used the sample run count, 15, instead of P5's actual population
    size, 100, which had inverted the verdict to "not consistent" --
    fixed in the script and reanalyzed from already-collected data,
    no re-run needed.) The billions-of-agents question, and population
    sizes beyond 500, remain untested -- these are three validated
    steps, not the program's conclusion. See item 15 below for a scoped
    path toward the billions-scale question itself.

15. **Vectorized population simulation (scoping only).** The current
    population scripts train agents one at a time in a plain Python
    loop; calibrated directly from P4/P5's own measured runtimes
    (0.22-0.27ms/agent-episode), literal brute-force simulation cannot
    reach anywhere near billions of agents at any practical increment
    (~21-25 *years* for one billion-agent run). `docs/symbolic_stabilization_vectorized_population_simulation_scoping.md`
    scopes a batched torch rewrite (of `agents/dqn_agent.py` and the
    `CueValidityEnv`/`MultiSymbolCueValidityEnv` pair) that could make
    10,000-100,000+ agents tractable, with a non-negotiable validation
    gate (must reproduce P1's published 20-agent result before being
    trusted for anything new) and an explicitly stated remaining gap
    to literal billions. **Build started: the validation gate passed.**
    Built `agents/dqn_agent_batched.py::BatchedDQNAgent` and
    `env/cue_validity_env_batched.py::BatchedCueValidityEnv`, then ran
    the non-negotiable validation
    (`docs/symbolic_stabilization_population_vectorized_validation.md`):
    15 fresh runs at population size 20, matching P1 exactly. Result:
    mean final validity 0.340112 vs. P1's published 0.340 (relative
    error 0.03%) -- decisively within the pre-registered 10% tolerance,
    with SD a plausible 1.4x P1's own (descriptive only, not part of
    the pass/fail criterion; consistent with the one acknowledged,
    deliberate numerical difference from the sequential implementation
    that the agent's own docstring documents). Also notably faster even
    at this tiny population size: 3.4s/run vs. the sequential
    implementation's 13.2s/run on this container's CPU. **Disclosed
    process note:** the validation script was written and run before
    its own design document was committed, breaking this project's
    usual pre-register-before-data-collection discipline -- the
    quantitative threshold was fixed in code before `run()` was called,
    but not externalized first; see that document's own opening section
    for the full disclosure. **The payoff was then demonstrated: N=10,000**
    (`docs/symbolic_stabilization_population_vectorized_scaleup10000.md`,
    pre-registered properly this time, before any data collection).
    15 fresh runs at population size 10,000 -- 100x beyond P4's own
    published scale, two things nothing in this project's history
    could previously test at once: feasibility (239.83s/run, ~47x
    faster than the sequential implementation's extrapolated ~3.1
    hours at this scale, though sub-linear rather than flat scaling --
    replay-buffer memory traffic grows with population size) and the
    mean-field argument's next real data point. Both pre-registered
    readings came back decisively consistent: mean 0.340323 vs. P1's
    0.340249/P4's 0.340121 (0.02%/0.06% relative error), and a formal
    variance-scaling F-test against P4's own N=100 variance is not
    close to rejecting 1/N scaling (observed ratio 0.0116 vs. predicted
    0.01, p=0.786) -- the SD itself collapsed to 0.0005, roughly 1/9th
    of P4's own 0.0046. Four points (N=20 sequential, N=100 sequential,
    N=20 batched, N=10,000 batched) now support convergence toward an
    infinite-population limit, two orders of magnitude past anything
    brute-force simulation reached in this project's history. Caught
    and fixed one latent bug via smoke-testing before this run (a
    variance-scaling predicted-ratio constant computed once at module
    load rather than from the population size actually in effect --
    the same class of bug as P6's own disclosed one, this time caught
    before, not after, folding results in). Still open: the
    multi-symbol population modules (P2/P3/P5/P6) have no batched
    counterpart yet, and N=100,000+ (this implementation's own stated
    ceiling) remains untested. Complements rather than replaces a possible
    mean-field/convergence argument built from P1-P5's own already-flat
    equilibrium means, which the scoping doc also names as an
    independent, cheaper option. **N=100,000 checked and found
    infeasible on this container, by calculation rather than by
    attempting and risking a crash:** the replay buffers alone
    (`replay_state`/`replay_next_state`/`replay_action`/`replay_reward`/
    `replay_done`, `replay_size=8000`, `state_size=6`) scale at
    ~0.512MB/agent, so N=100,000 would need ~51.2GB against this
    container's ~15-16GB available (confirmed via `free -h`). This
    narrows the scoping document's originally speculative
    "10,000-100,000+" ceiling to a concrete, measured one: roughly
    N~20,000-23,000 agents is the safe limit with the current
    `replay_size=8000` design on this container, not a number anywhere
    near 100,000. A smaller `replay_size` could push this further but
    would need its own fresh validation against P1, since it changes a
    hyperparameter the N=20/N=10,000 validation runs held fixed. Next
    candidate: a batched counterpart for the multi-symbol population
    modules (P2/P3/P5/P6), which is new territory, not blocked by this
    specific memory ceiling at the scales validated so far, since
    `BatchedDQNAgent`'s `state_size`/`action_size` are already generic
    (confirmed by reading `MultiSymbolLinearAgentWrapper` in
    `experiments/symbolic_stabilization_identity_experiment.py`, which
    passes `env.feature_dim`/`env.action_count` straight through to
    `DQNAgent` with no single-cue-specific assumption) -- only a
    `BatchedMultiSymbolCueValidityEnv` counterpart to
    `BatchedCueValidityEnv` is missing. **Built and validated against
    P2:** `env/multi_symbol_cue_validity_env_batched.py::BatchedMultiSymbolCueValidityEnv`
    generalizes `BatchedCueValidityEnv` to N independently-interveneable
    symbols (10 new unit tests, plus a direct training smoke test
    confirming positive proxy-dependence on a 2-symbol population
    before any validation data was collected). The validation run
    (`docs/symbolic_stabilization_population_multisymbol_vectorized_validation.md`,
    pre-registered and committed before data collection this time)
    reproduced P2's own `interacting_n2_real` 20-agent, 2-symbol
    equilibrium: mean final-acquisition-round validity (target symbol)
    0.162588 vs. P2's published 0.162097 -- 0.30% relative error,
    decisively within the 10% tolerance. SD ratio 1.4278, landing
    almost exactly on the single-symbol validation's own 1.4056 --
    independent confirmation that the one acknowledged
    batched-vs-sequential numerical difference has a small, consistent
    effect, not noise. **The multi-symbol payoff was then demonstrated
    at N=10,000 too**
    (`docs/symbolic_stabilization_population_multisymbol_vectorized_scaleup10000.md`,
    pre-registered before data collection, mirroring the single-symbol
    N=10,000 scale-up exactly). 15 fresh runs, both pre-registered
    readings decisively consistent: mean 0.162881 vs. P2's N=20 mean
    0.162097 (0.48% relative error) and P5's N=100 mean 0.163149
    (0.16% relative error), and a variance-scaling F-test against
    P5's own N=100 variance landed almost exactly on the 1/N-predicted
    ratio (observed 0.010005 vs. predicted 0.010000, p=0.999) -- the
    tightest confirmation of 1/N scaling anywhere in this project's
    history. Both lineages (single-symbol and multi-symbol) are now
    validated at N=20 and demonstrated at N=10,000, giving independent
    support for the mean-field argument from two different
    environments and mechanisms. (Process note: the first attempt at
    this run auto-backgrounded and was stopped at the default 30-minute
    limit after 11 of 15 runs; resumed cleanly from the checkpoint with
    no lost work or re-run, exactly as this project's checkpointing
    discipline is meant to guarantee. A stop-hook prompt asked to
    commit the partial checkpoint mid-run; this was declined, following
    this project's own standing rule never to commit a checkpoint CSV
    while its background run is still in progress, and the complete
    15-run result was committed only after the resumed run finished.)
    No multi-symbol population size beyond 10,000 has been tested, and
    N=100,000+ remains the same measured memory ceiling as the
    single-symbol lineage (the multi-symbol environment's slightly
    larger per-agent state makes its own ceiling marginally lower, not
    higher). **The memory ceiling was then pushed directly, via a new
    lever, not a bigger container.** A quick multi-seed check first
    ruled out the obvious lever: reducing `replay_size` shifts the
    population's own equilibrium to a different, higher attractor
    (~0.40-0.42 at `replay_size=2000` vs. ~0.35-0.36, matching P1's
    0.340, at the original 8000) -- a real finding, now excluded as a
    memory lever anywhere in this project (see
    `docs/symbolic_stabilization_population_vectorized_replay_dtype_scaleup.md`).
    Reduced-precision replay storage (`replay_dtype`/`replay_action_dtype`
    on `BatchedDQNAgent`: float16 for state/reward/done, int8 for
    action, cast back up to float32/long immediately before any
    arithmetic in `train_step`) was checked the same way and found not
    to shift the equilibrium -- pursued instead, pushing the ceiling
    ~2.2x for both lineages (to ~51,724 and ~45,454 agents). Both
    lineages were re-validated at N=20 against the new dtype before any
    scale-up data was collected (single-symbol 0.16%, multi-symbol
    0.53% relative error, both decisively inside tolerance), then
    scaled to **N=40,000** for both -- 4x beyond the already-demonstrated
    N=10,000. Both lineages confirm mean-field convergence on both
    pre-registered counts: single-symbol mean 0.340316 (SD=0.000253)
    vs. P1's 0.340249/P4's 0.340121 (0.02%/0.06% relative error),
    variance F-test p=0.73 against the predicted 100/40,000=0.0025
    ratio; multi-symbol mean 0.162905 (SD=0.000064) vs. P2's
    0.162097/P5's 0.163149 (0.50%/0.15% relative error), variance
    F-test p=0.12 against the same ratio -- both lineages' tightest SD
    of any population-size point tested yet. (Process note: each run
    at this scale took considerably longer than extrapolated from
    N=10,000, needing several resume cycles; checked directly via
    `free`/`ps` and confirmed compute-bound, not a leak -- RSS matched
    the expected per-agent memory calculation almost exactly, no swap
    used, consistent with cache-locality effects as the replay-buffer
    tensors outgrow the container's cache at this size.) This is now a
    seventh and eighth population-size point for each lineage. No
    population size beyond ~40,000-45,000 has been tested, and the
    original billions-of-agents question remains exactly as open as
    item 12 and the scoping document's own honest ceiling always
    stated.

### Tier 4 -- process/rigor, not an experiment

(none currently open)

### Closed (for reference -- do not re-open without a specific new reason)

- **Four-experiment attempt at a causal (not just observational)
  confirmation of Section 7.35's advantage-normalization mechanism**
  (Sections 7.38-7.41: `docs/symbolic_stabilization_ppo_advantage_std_ablation.md`,
  its repeat, the narrower intervention-phase-only `..._v2.md`, and its
  repeat) -- closed as a design-method finding, not a resolved causal
  question. Attempt 1 (30 seeds, whole-run pinning): one manipulation
  check narrowly missed correction. Attempt 2 (60 seeds, same design):
  revealed this was not a power problem -- both own-effect sizes shrank
  rather than sharpened, diagnosing whole-run pinning itself as a
  confound. Attempt 3 (30 seeds, intervention-phase-only pinning):
  restored N=1's sensitivity, leaving N=3 narrowly short in what looked
  like a genuine power case (effect size steady, not shrinking).
  Attempt 4 (60 seeds, same narrower design): the power-case reading
  did not hold -- N=3's effect size shrank again (d=0.481->0.347), the
  same signature that identified attempt 2's design as confounded. Two
  different pinning windows (whole-run, intervention-phase-only) have
  now both failed via this signature. Per the pre-registered reading
  rule, no further seed-count escalation of fixed-divisor substitution
  is attempted. The mechanism remains identified observationally
  (Section 7.35), not causally confirmed. **If this line is picked up
  again, it needs a fundamentally different method** -- a paired/
  within-seed design, or dynamically matching N=3's own raw-advantage
  trajectory rather than substituting a static constant -- not another
  variant of fixed-divisor pinning.

- **Process audit finding: `holm_bonferroni` consolidated to one
  canonical implementation.** Not a Future Research item -- found via
  a self-audit of the research program's own practices. The function
  that turns every experiment's raw p-values into its pre-registered
  significance verdicts had been independently copy-pasted into 37 of
  ~45 experiment scripts plus `analysis/multiple_comparison_correction.py`,
  with no shared import and no dedicated unit test anywhere in the
  suite, despite being the single most load-bearing statistical
  function in the whole project. Manually verified all 38 copies were
  logically identical (cosmetic variable-naming differences only, one
  genuinely distinct richer-tuple wrapper in the correction module)
  before consolidating to `analysis/stats.py::holm_bonferroni`, adding
  six known-answer unit tests (`tests/holm_bonferroni_test.py` --
  tie-handling, the step-down monotonicity property specifically,
  capping at 1.0, input-order preservation), and updating every caller
  to import it. Behavior-preserving: the retrospective correction
  report's output is unchanged.

- External, out-of-repository timestamping of pre-registrations
  (Section 13.2 item 6; `docs/preregistration_timestamping.md`,
  `scripts/timestamp_preregistration.py`) -- GitHub issue-comment
  `created_at` (server-set, not retroactively editable) rather than
  OpenTimestamps/Bitcoin anchoring, since the OTS calendar-server hosts
  are not on this environment's network allowlist. Backfilled for all
  49 existing pre-registration docs (issue #1 on the public repo, one
  comment per doc, logged in `docs/preregistration_timestamp_log.csv`).
  Run the script on any new pre-registration doc going forward; true
  cryptographic anchoring remains a flagged upgrade path if the OTS
  hosts are ever allowlisted.

- Joint capacity x representation x intervention sweep
  (`docs/research_report.md` Section 13.2 item 3; Section 7.10) --
  the established capacity dose-response does not generalize as a
  single architecture-wide property: it reverses sign for
  `neural_raw` x `reverse` and reveals a capacity-dependent floor for
  `neural_interaction_only` x `decorrelate` that a single default
  width could not show.
- Family C hidden-stochastic-reward-variable reconstruction
  (`docs/research_report.md` Section 13.2 item 4; Section 7.11) --
  `spurious_correlation_experiment.py`'s reconstruction confirms the
  diagnosis once the metric is corrected (state-value, not within-
  state action-value comparison); `temporal_distractor_experiment.py`'s
  reconstruction was scoped out for a stated structural reason.
- Dose-response extension to N=6/N=7 and exponent stability (item 1,
  Section 7.19).
- Architecture generalization to PPO at N=1/N=2 (item 3's own-effect
  half; Section 7.21) -- closed in the "inapplicable, not informative"
  sense; the *different*-algorithm version of item 3 is still open
  (Tier 3, #9 above).
- Target-validity's effect on interference magnitude, at two levels
  (item 4's first half; Section 7.22) and then confirmed monotonic
  across two added interior points (item 4's remaining half; Section
  7.28, S24) -- item 4 is now fully closed.
- Proportional interference under uncertainty, properly powered (item
  5, Section 7.23).
- Long-run extinction extended to the interference-suppressed case and
  the full-extinction architecture (item 6, Section 7.25).
- Higher-powered RMSprop isolation repeat (item 2's aggregate half;
  Section 7.26) and the per-weight update trajectory inspection (item
  2's remaining half, Section 7.27, S23) -- Future Research item 2 is
  now fully closed, confirmed from the aggregate endpoint down to the
  per-weight trajectory itself.
- PPO capacity-sweep seed top-up, widths 16/64 (`README.md` Open
  Items, `docs/research_report.md` Section 13.2 item 1,
  `docs/cue_validity_ppo_capacity_sweep_topup.md`) -- the apparent
  non-monotonic capacity curve at n=15 did not replicate at n=30;
  converges with the main comparison's own null.
- `neural_interaction_only` exploration-matched confirmation
  (`README.md` Open Items,
  `docs/cue_validity_grid_interaction_exploration_matched.md`) -- the
  reversed-direction result at v=0.5 is confirmed as a naive-arm
  exploration-schedule artifact with its own significance test; the
  same corrected baseline also revealed a real, previously-masked own
  effect at v=0.95 (Section 7.7).
- Mechanistic model extension (item 7's remaining half; Section 7.29,
  S25, `docs/symbolic_stabilization_mechanistic_model_extension.md`) --
  a role-asymmetric competitor-discount weight only partially closes
  the target-validity held-out gap (1/3 points; fitted weight approx 1,
  not the fix), while an uncertainty multiplier closes its gap cleanly
  (1.5% error on a fresh held-out point). Item 7 is closed in the
  "one gap resolved, one narrowed but not resolved" sense -- a more
  structured (non-scalar) role-asymmetry account remains open if
  pursued further, but is not queued in any tier below.
- Population endogenous-validity pilots P1 and P2 (item 8's "tractable
  first step"; `docs/research_report.md` Section 13.1 "Update" and
  follow-up paragraphs) -- the full ecosystem-scale claim is still open
  (Tier 3, #12 above).
- Population equilibrium-validity dose-response, P3 (item 8's
  "targeted follow-up on the one concrete lead";
  `docs/symbolic_stabilization_population_equilibrium_validity_dose_response.md`) --
  P1/P2's incidental two-point observation (equilibrium validity lower
  with a real companion than a dummy or none) is confirmed, with fresh
  data and a new intermediate companion point, as a clean, decisive,
  monotonic dose-response: all three consecutive pairs decline and
  survive Holm correction (d=5.1, 8.3, 12.9), and the equilibrium
  itself grows tighter, not just lower, as the companion becomes more
  informative.
- PPO entropy-coefficient sweep, the entropy-coefficient slice of item
  11/Section 13.2 item 5 (`docs/cue_validity_ppo_entropy_coefficient_sweep.md`,
  `docs/research_report.md` Section 7.12) -- raising entropy_coef (0.05,
  0.1) genuinely prevents the entropy collapse Section 7.9 diagnosed
  (confirmed by the final-entropy diagnostic), but this does not produce
  a working single-symbol baseline: none of 4 cells survive Holm
  correction, because the entropy bonus resists collapse identically in
  both arms rather than selectively where the cue is informative. This
  specific hyperparameter is ruled out; item 11 and item 9 both remain
  open on learning rate, clip range, and GAE lambda.
- PPO learning-rate sweep, the learning-rate slice of item 11/Section
  13.2 item 5 (`docs/cue_validity_ppo_learning_rate_sweep.md`,
  `docs/research_report.md` Section 7.13) -- lowering `lr` (1e-4, 3e-5)
  also ruled out, via a different failure mode than entropy
  coefficient's: the lower level (3e-5) leaves the policy undertrained
  (final entropy near the theoretical maximum in both arms, no
  meaningful differentiation) rather than preserving a signal, and the
  intermediate level's closest cell (p=0.076) neither survives
  correction nor replicates across both validity levels. Item 11 and
  item 9 both remain open on clip range and GAE lambda.
- PPO clip-range sweep, the clip-range slice of item 11/Section 13.2
  item 5 (`docs/cue_validity_ppo_clip_range_sweep.md`,
  `docs/research_report.md` Section 7.14) -- tightening `clip_eps`
  (0.1, 0.05) also ruled out: the entropy diagnostic shows a real but
  much weaker slowed-convergence effect than learning rate's (0.08-0.16
  vs. 0.6-1.3), insufficient to produce a correction-surviving gap at
  either level (closest p=0.070).
- PPO GAE-lambda sweep and seed top-up, the fourth and final slice of
  item 11/Section 13.2 item 5
  (`docs/cue_validity_ppo_gae_lambda_sweep.md`,
  `docs/cue_validity_ppo_gae_lambda_seed_topup.md`,
  `docs/research_report.md` Sections 7.15-7.16) -- unlike the other
  three, this did not rule GAE lambda out. At `gae_lambda=0.0`, n=15
  found one correction-surviving cell with an unexplained mechanism
  (not reduced entropy collapse -- the pre-registration's own proposed
  explanation was ruled out by the entropy diagnostic itself) and a
  near-miss sibling cell; a seed top-up to n=40 confirmed both cells
  decisively (p=0.0003, p<0.0001), with effect sizes growing rather
  than shrinking -- the opposite of a small-sample-noise signature.
  **Item 11 is now fully closed** (all four hyperparameters tested,
  three ruled out, one confirmed), and **item 9 was unblocked**: this
  is the first confirmed, non-null, on-policy single-symbol
  persistence baseline in this research program.
- PPO capacity-sharing test at `gae_lambda=0.0`, item 9/Future
  Research item 3 (`docs/symbolic_stabilization_ppo_gae_lambda_interference.md`,
  `docs/symbolic_stabilization_report.md` Section 7.30, testing S26)
  -- the baseline above applied to the multi-symbol N=1/N=2 design.
  N1 replicates, N2 is significant, but the interference comparison
  grows rather than shrinks (3.5x), unlike any other architecture
  tested. Initially flagged as likely a measurement-scale artifact.
- PPO padded-shape control, item 9/Future Research item 3
  (`docs/symbolic_stabilization_ppo_gae_lambda_interference_padded_control.md`,
  `docs/symbolic_stabilization_report.md` Section 7.31) -- tested the
  flagged artifact hypothesis directly with a `[0.95, 0.0]` dummy
  companion, mirroring Section 7.3. **Reverses the flag:** shape
  explains only a minority of each arm's inflation (10.7% decorrelate,
  32.0% naive); the majority (89.3%, 68.0%) requires the companion to
  be genuinely informative. The growth is substantially real, not a
  scale artifact.
- PPO N=3 extension, item 9/Future Research item 3
  (`docs/symbolic_stabilization_ppo_gae_lambda_n3_extension.md`,
  `docs/symbolic_stabilization_report.md` Section 7.32) -- tested
  whether the growth continues past N=2, mirroring how every other
  dose-response finding in this report was extended. **Confirmed:**
  both pre-registered tests significant (holm p=0.0282, 0.000038);
  the progression (0.0091, 0.0322, 0.0574) is a genuine, continuing
  three-point dose-response, decelerating proportionally (3.54x then
  1.79x) but not absolutely -- the opposite pattern from the
  original shrinking dose-response. **Item 9's "is this real"
  question is resolved** (yes, and dose-graded).
- PPO per-weight trajectory inspection, item 9/Future Research item 3
  (`docs/symbolic_stabilization_ppo_gae_lambda_per_weight_trajectory.md`,
  `docs/symbolic_stabilization_report.md` Section 7.33) -- adapted
  S23's per-weight-column instrumentation to PPO's hidden layer
  (`net.shared[0]`) to test *how* the growth happens, comparing N=1
  vs. N=3's decorrelated weight-column trajectory through
  intervention. **Not localized:** no checkpoint significant (holm
  p=0.616, 0.616, 0.417 at blocks 5/15/30), though the effect size
  grows monotonically (d=0.206 to 0.394) and both conditions'
  weight-column norms mildly grow rather than decay -- but far too
  little to explain the aggregate metric's 6.3x N1-to-N3 ratio. This
  is a genuine negative result at this specific probe, not evidence
  against the already-confirmed effect; it points toward the actor
  head or hidden-layer interactions with the companion symbols' own
  weights as the next diagnostic.
- PPO hidden-layer vs. actor-head locus test, item 9/Future Research
  item 3 (`docs/symbolic_stabilization_ppo_gae_lambda_actor_head_trajectory.md`,
  `docs/symbolic_stabilization_report.md` Section 7.34) -- split the
  two remaining candidate loci into independent, Holm-corrected
  families at the same N=1-vs-N=3 checkpoints. **Neither supports the
  hypothesis:** the hidden-delta family is non-significant throughout
  (d=0.148, 0.096, 0.155); the actor-head family *is* significant at
  block 30 (holm p=0.0098) but in the opposite direction -- N=1's
  causal-row norm grows more than N=3's, not less. Three consecutive
  probes (input weight, hidden activation, actor-head weight) now
  rule out any single component's magnitude as the explanation for a
  6.3x aggregate difference.
- PPO critic head vs. advantage-normalization locus test, item 9/Future
  Research item 3
  (`docs/symbolic_stabilization_ppo_gae_lambda_critic_and_advantage_trajectory.md`,
  `docs/symbolic_stabilization_report.md` Section 7.35) -- the last
  two candidate loci flagged by Section 7.34, each its own
  Holm-corrected family. **Found the mechanism:** the critic-probe
  family is non-significant at every checkpoint (d=-0.004, 0.114,
  -0.205); the advantage-std family is significant at every
  checkpoint (holm p<0.0001; d=-2.5 to -4.8), with N=3's raw
  advantage-batch std smaller than N=1's throughout. Since PPO divides
  advantages by this std before applying them as the update weight, a
  smaller raw std at higher N mechanically produces a bigger
  normalized update for the same signal. **Item 9's "why" question is
  now resolved: PPO's own advantage-normalization step is the
  mechanism**, not the critic or any weight's magnitude. Lower-priority
  remainder: why the raw std is smaller at higher N, and whether the
  clipped-surrogate ratio or entropy bonus play any further role.
- Third environment, reward-topology half, item 10
  (`env/multi_step_causal_env.py`,
  `docs/symbolic_stabilization_multistep_causal_topology.md`,
  `docs/symbolic_stabilization_report.md` Section 7.36) -- two
  temporally-separated, partial-credit causal checkpoints per episode
  (the cue is observed exactly at the first checkpoint, matching every
  other environment's `cue_phase == target_phase` convention for a
  memoryless agent; an earlier draft that separated the two was caught
  and fixed during smoke-testing). Own-effect-plus-interference design,
  DQN-style linear agent, 30 seeds per condition. **All three tests
  significant** (p<0.0001; d=2.956, 2.846, -7.702): own-effect
  replicates at N=1 and N=2, and interference *shrinks* N2 vs. N1 in
  the standard direction -- the PPO growth anomaly (item 9) does not
  generalize to this environment, confirming it is specific to that
  algorithm/hyperparameter combination.
- Third environment, continuous-control half, item 10
  (`env/continuous_control_cue_env.py`,
  `agents/continuous_policy_agent.py`,
  `docs/symbolic_stabilization_continuous_control_topology.md`,
  `docs/symbolic_stabilization_report.md` Section 7.37) -- continuous
  hidden state, continuous Gaussian-noisy cue observations, continuous
  action in [-1,1], dense squared-error reward; one-step episodes
  (there is no multi-step credit-assignment problem left once both
  state and action are continuous). Required new agent infrastructure
  (`ContinuousPolicyAgent`: batched REINFORCE-with-baseline, Gaussian
  policy with an externally-annealed fixed std rather than a learned
  one -- a learned std was found by direct experimentation to collapse
  before the mean converged, causing the naive baseline to drift
  toward the action boundary; fixed by mirroring this project's own
  epsilon-schedule and rollout-block conventions). Persistence metric:
  action sensitivity (continuous analog of `proxy_dependence`). **All
  three tests significant** (p<0.0001 except N2_own_effect
  p=3.9e-05; d=4.144, 1.170, -2.507): own-effect replicates at N=1 and
  N=2, interference shrinks in the standard direction. **Item 10 is
  now fully closed**, in both the reward-topology and continuous-
  control halves -- the PPO growth anomaly remains unique to that one
  algorithm/hyperparameter combination.
