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

1. **Per-weight update trajectory inspection** (`docs/symbolic_stabilization_report.md`
   Future Research item 2). The optimizer-isolation chain now
   decisively implicates Adam's adaptive normalization over momentum
   (Section 7.26), but only via aggregate retention ratios. Directly
   inspecting per-weight updates during the post-intervention phase
   (Adam vs. SGD, on the decorrelated symbol's weights specifically)
   would confirm the mechanism at a finer grain than this chain has
   gone to so far.
2. **PPO capacity-sweep seed top-up** (`README.md` Open Items;
   `docs/research_report.md` Section 13.2 item 1). The main
   persistence-comparison top-up is already done and resolved to a null
   at n=30. What remains is narrower: the capacity sweep (widths 16/64)
   was left at n=15 and its sign-reversal at width 64 (d=-0.29/-0.13) is
   reported as underpowered, not negative -- the report itself
   deprioritizes this (a sweep around an effect that didn't survive is
   lower priority than it first appeared), but it is still open. Same
   fix as Discipline item 5 -- rerun fresh at a higher seed count.
3. **Formalize the `neural_interaction_only` diagnosis into a
   pre-registered test** (`README.md` Open Items,
   `docs/cue_validity_grid_neural_reversal_interaction.md`). The
   reversed-direction result at v=0.5 is already diagnosed: a direct
   diagnostic rerun matching the naive arm's exploration schedule to the
   decorrelate arm's roughly halved its variance and mean magnitude,
   bringing it back to decorrelate's own floor. What remains is turning
   that single diagnostic run into a proper pre-registered comparison
   with its own significance test.

### Tier 2 -- moderate novelty, clear next step, builds directly on a validated result

4. **A targeted follow-up on the population pilots' one concrete lead**
   (`docs/symbolic_stabilization_report.md` Future Research item 8).
   P1/P2 both found a clean null on their primary (self-produced vs.
   exogenous) comparison, but a specific, unexplained descriptive
   pattern survived: the feedback loop's own equilibrium validity is
   lower with a real companion present (0.162) than with a dummy one
   (0.292) or none at all (0.340). A new, purpose-built pilot could test
   this directly rather than treat it as a byproduct.
5. **Extend the mechanistic model** (`docs/symbolic_stabilization_mechanistic_model.md`,
   Future Research item 7). The shared-capacity model fits the axis it
   was built from but fails both held-out predictions. A
   role-asymmetric salience term (target vs. competitor) and a separate
   uncertainty mechanism are the two specific, named gaps.
6. **Sweep more target-validity levels** (Future Research item 4).
   Only 0.5 and 0.95 have been tested; whether the proportional-cost
   relationship is monotonic across more values is open.
7. **A joint capacity x representation x intervention sweep**
   (`docs/research_report.md` Section 13.2 item 3), replacing the
   current set of largely independent one-axis sweeps.
8. **Empirically confirm the hidden-stochastic-reward-variable
   explanation** for Family C's genuine nulls (Section 13.2 item 4) by
   directly reconstructing `spurious_correlation_experiment.py`/
   `temporal_distractor_experiment.py` with the variable added, rather
   than resting on the design-level argument alone.

### Tier 3 -- bigger investment; new infrastructure or validation needed before the real question is even testable

9. **Capacity-sharing interference on an on-policy algorithm that
   actually shows a real single-symbol effect** (Future Research item
   3). PPO's own single-symbol null makes the multi-symbol question
   inapplicable, not negative -- a different algorithm or tuning with a
   real baseline effect is needed first.
10. **A third, structurally distinct environment** (continuous control,
    or a different reward topology) (Section 13.2 item 2), to test
    cross-environment replication's generality beyond the two
    gridworld-style environments used so far.
11. **A systematic PPO hyperparameter sweep** (learning rate, clip
    range, GAE lambda, entropy coefficient) (Section 13.2 item 5),
    beyond the single default configuration and one capacity axis
    already tested.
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
    program, not a quick follow-up.

### Tier 4 -- process/rigor, not an experiment

13. **External, out-of-repository timestamping of pre-registrations**
    (Section 13.2 item 6), as a stronger reproducibility guarantee than
    reliance on git commit history alone.

### Closed (for reference -- do not re-open without a specific new reason)

- Dose-response extension to N=6/N=7 and exponent stability (item 1,
  Section 7.19).
- Architecture generalization to PPO at N=1/N=2 (item 3's own-effect
  half; Section 7.21) -- closed in the "inapplicable, not informative"
  sense; the *different*-algorithm version of item 3 is still open
  (Tier 3, #9 above).
- Target-validity's effect on interference magnitude at two levels
  (item 4's first half; Section 7.22) -- monotonicity across more
  levels is still open (Tier 2, #6 above).
- Proportional interference under uncertainty, properly powered (item
  5, Section 7.23).
- Long-run extinction extended to the interference-suppressed case and
  the full-extinction architecture (item 6, Section 7.25).
- Higher-powered RMSprop isolation repeat (item 2's own half; Section
  7.26) -- the per-weight-trajectory half is still open (Tier 1, #1
  above).
- Population endogenous-validity pilots P1 and P2 (item 8's "tractable
  first step"; `docs/research_report.md` Section 13.1 "Update" and
  follow-up paragraphs) -- the concrete equilibrium-validity lead is
  still open (Tier 2, #4 above), and the full ecosystem-scale claim is
  still open (Tier 3, #12 above).
