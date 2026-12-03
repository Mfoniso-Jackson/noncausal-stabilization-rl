# Multi-Agent / Ecosystem-Scale Extensions: A Scoping Document (No Code, No Data)

Written in response to `docs/symbolic_stabilization_report.md` Future
Research item 8 ("multi-agent or ecosystem-scale extensions... connecting
this line of work to the original research directive's broader
motivating questions about large-scale learning systems"), at the user's
explicit request for scoping only. **No code has been written and no data
has been collected for this.** This is a design proposal, not a
pre-registration: it fixes no hypothesis, no success criteria, and no
experimental parameters. If and when the user chooses to proceed, the
actual next step would be a proper pre-registration document, written and
committed before any new environment code runs, following this project's
standing discipline.

## 1. This is not a natural extension of anything in either report

Every result in both `docs/research_report.md` and
`docs/symbolic_stabilization_report.md` is a single-agent study: one
learner (or, in this report, one learner facing several symbols at once),
measured against controls that isolate that one agent's own training
history. `docs/research_report.md` Section 13.1 already states precisely
why this is narrower than the phenomenon the project was originally
motivated by -- "non-causal stabilization that *emerges* from the
interaction of very large populations of agents... potentially billions,
co-existing in a shared ecosystem" -- and lists four specific assumptions
of this project's existing methodology that stop holding at population
scale: **endogenous cue validity** (a cue's informativeness could itself
be produced by, and drift with, the population's own reliance on it,
rather than being a fixed environment parameter `v`); **correlated, not
independent, agents** (this project's entire statistical methodology --
Cohen's d, Holm-Bonferroni-corrected t-tests on independent seeds --
assumes independence across runs, which a population that shares an
environment or imitates itself breaks outright); **selection effects**
(in a population with turnover, prevalence of a cue-dependent strategy
reflects who survived, not only how persistent any one agent's own
dependence is); and **computational scope** (population-scale multi-agent
RL is its own unsolved systems problem, independent of anything about
non-causal cues specifically). This document takes all four as given --
it is scoping *how* to take a first, tractable step given those
constraints, not re-deriving why they matter.

This report's own contribution, on top of that companion-report
framing, is the **multi-symbol capacity-sharing mechanism** (Sections
7.2-7.24): persistence on one symbol depends on how many other
concurrently-valid symbols are present and how valid they are, not just
on that symbol's own validity in isolation. Scoping item 8 well means
asking not just "does the companion report's single-cue population
question apply here too" but "does *this report's* specific finding --
capacity-sharing across symbols -- interact with population-scale
feedback loops at all," which is a meaningfully different, harder
question than the companion report's own sketch addresses.

## 2. The design space: two independent axes

**Axis A -- do agents interact?**
- **Independent population**: many agents, each trained on its own
  separate environment instance, with no coupling between them at all.
- **Interacting population**: agents share an environment (or a
  population-level statistic) such that one agent's behaviour changes
  what another agent experiences -- the minimum structure needed for a
  genuine feedback loop, and for "emergence" to mean anything beyond
  "the same thing happens to many agents independently."

**Axis B -- single-cue or multi-symbol?**
- **Single-cue**: one binary cue per agent, cue validity potentially
  endogenous to the population (the companion report's own framing,
  Section 13.1).
- **Multi-symbol**: each agent faces several concurrently-valid symbols
  (this report's `MultiSymbolCueValidityEnv`), with capacity-sharing
  interference as the within-agent mechanism, now embedded in a
  population.

These cross to four design points.

### A x single-cue, A x multi-symbol ("independent population" quadrants)

**These are not new experiments.** An independent population of agents,
each run on its own separate environment instance with no coupling, is
*already exactly what this project's existing seed counts are* -- every
experiment in both reports already trains 15-40 independently-seeded
agents per condition and reports across-seed statistics. Explicitly
re-running "many independent agents" as a dedicated "population" study
would not establish anything beyond what every existing experiment in
this project already establishes implicitly: that the within-agent
findings replicate across many independent instances. The one genuinely
new thing an independent-population framing *could* add -- a
population-level prevalence metric, e.g. "what fraction of a population
of this size would still show the effect" -- is a relabeling of a
quantity already computable from existing per-seed data (the fraction of
already-collected seeds whose individual effect exceeds some threshold),
not a reason to collect new data. **Recommendation: do not run these as
separate experiments.** If a population-level prevalence framing of
already-existing results would be useful for a specific purpose, that is
a re-analysis of data already on disk, not a new environment or a new
pre-registration.

### Interacting population x single-cue (B1)

This is the companion report's own already-sketched "tractable first
step" (`docs/research_report.md` Section 13.1, quoted in full there): a
small population (order 10-1000) of agents sharing an environment in
which cue validity is a function of the population's own aggregate
action distribution rather than a fixed parameter -- the minimal change
that introduces a genuine feedback loop. This document does not propose a
different design for this quadrant; it adopts that one, and spells out
what building it would actually require.

**New machinery needed, none of which exists in this repository today:**
- A population-level environment wrapper (not a single `CueValidityEnv`
  instance): something that tracks each agent's own action each round and
  computes an updated, shared validity signal from the population's
  aggregate behaviour before the next round.
- A round-based (not continuous per-agent) training loop, since the
  validity update requires synchronizing across the whole population
  between rounds.
- A new **population-level naive control**. The companion report's
  Section 13.1 names this explicitly as a requirement, not an
  afterthought: a population trained with the same *realized* validity
  trajectory but supplied exogenously (not produced by that population's
  own behaviour), to isolate whether the feedback loop itself, rather
  than just correlated/noisy exposure to a changing validity, is doing
  anything. Designing this control well is probably the single hardest
  new-methodology problem this quadrant poses -- a naive population run
  on a *different* agent's recorded validity trajectory is the most
  direct analogue of this project's existing naive-control convention,
  but "the same trajectory, not self-produced" has no single-agent
  precedent to copy.
- A new population-level metric (prevalence/market-share of continued
  cue-dependence after a population-level intervention), since
  individual `proxy_dependence` does not by itself capture what
  "population-level persistence" should mean when membership and
  behaviour are both aggregate quantities.
- A new statistical methodology for correlated, non-independent units.
  The unit of replication can no longer be "one agent" (agents within one
  population run are not independent of each other); it has to be "one
  independently-initialized population run." Existing Cohen's-d/t-test
  machinery would apply again at that level, but only if enough
  *independent population runs* (not agents within a run) are collected
  -- likely still on the order of 10-15, to match this project's own
  established convention, but now each one of those 10-15 units is an
  entire population, not a single agent.

**What it would tell us**: whether the companion report's single-cue
persistence finding is robust to, amplified by, or qualitatively changed
by an endogenous-validity feedback loop -- the most direct test available
of whether anything in this project's single-agent results generalizes
toward the originally-motivating emergent-ecosystem claim, without
jumping all the way to that claim's full scale.

**What it would not tell us**: anything about this report's own
multi-symbol capacity-sharing mechanism, since this quadrant is
deliberately single-cue, matching the companion report's own scope.

**Rough cost**: mostly engineering, not compute. If per-agent training
cost is comparable to this project's existing linear-agent conditions
(low single-digit seconds per seed), a single population run of, say,
50 agents is roughly 50x one existing seed's cost; 10-15 independent
population replications of that puts total compute at roughly 500-750x
a single existing experiment's -- almost certainly still tractable (low
tens of minutes to a few hours, not days), but a full order of magnitude
beyond anything run in this project to date, and the real cost is in
designing and validating new environment, control, and statistics code
that has no close precedent to copy from the rest of this repository.

### Interacting population x multi-symbol (B2)

The genuinely novel combination, and the one that most directly answers
item 8 as framed in *this* report rather than the companion report's: do
agents facing a multi-symbol capacity-sharing environment, embedded in a
population where one or more symbols' validity is itself endogenous to
the population's aggregate behaviour, show a population-scale
interaction between the two mechanisms -- e.g., does a population-level
feedback loop amplify or dampen the within-agent capacity-sharing
dose-response this report establishes, or leave it unchanged?

This requires everything B1 requires (population wrapper, round-based
training, a population-level naive control, a population metric, a
correlated-units statistical methodology) *plus* this report's own
multi-symbol machinery layered on top of all of it, plus new design
decisions B1 does not face: which of several concurrent symbols (if any)
has population-endogenous validity, whether that endogeneity is
symbol-specific or shared across symbols, and how to construct a
population-level analogue of this report's padded-shape controls (to
separate a genuine population-level capacity-sharing effect from a
population-level action-space or coordination-cost artifact, the same
distinction Sections 7.3/7.5 draw at the single-agent level).

**Rough cost**: strictly more than B1 on every axis above (more new code,
more new design decisions, the same order-of-magnitude compute increase
compounded by this report's own multi-symbol action-space growth), and
carries a meaningfully higher design-risk: B1's control design (the
hardest open methodological question in this whole scoping exercise) is
unvalidated until it has actually been built and checked once; building
B2 before that validation compounds two sources of risk (an unproven
population-control methodology and a new multi-symbol-population
interaction) in a single experiment, which this project's own established
discipline (isolate one new variable at a time, as in Sections 7.13-7.20's
optimizer-isolation chain) argues against.

## 3. Recommendation

- **Do not treat "independent population" (Axis A) as a separate
  experiment.** It is already what this project's existing seed counts
  are; anything it could add is a re-analysis of data already on disk.
- **B1 (interacting population, single-cue) is the right next tractable
  step, if this line of work is pursued at all.** It is the companion
  report's own already-identified minimal step toward the ecosystem
  claim, it isolates the one genuinely new methodological risk (the
  population-level naive control and correlated-units statistics) from
  this report's own separate multi-symbol complexity, and it directly
  answers the broader research-directive question Section 13.1 names,
  even though it does not yet touch this report's own specific
  contribution.
- **B2 (interacting population, multi-symbol) is the more interesting
  question for this report specifically, but should wait until B1's new
  machinery exists and has been validated once in the simpler case.**
  Attempting it first would mean debugging an unprecedented population
  control methodology and a new multi-symbol-population interaction at
  the same time, with no working simpler case to fall back on if
  something looks wrong.
- **Neither B1 nor B2 is "billions of agents."** Both are scoped at the
  companion report's own suggested order (10-1000 agents per population
  run), explicitly not attempting the originally-motivating emergent-
  ecosystem claim at anything near its intended scale, and explicitly not
  attempting genuine multi-agent credit assignment or co-adaptation
  (agents here would still each optimize their own, independent reward;
  only the *environment* each one sees becomes a function of population
  behaviour, not a general-sum multi-agent RL setup). Both remain, as the
  companion report already states, a different and much narrower claim
  than the original billions-of-agents motivation -- a tractable first
  step toward it, not a test of it.

## 4. What this document is not

This is not a pre-registration. No hypothesis is fixed, no population
size, replication count, or validity-feedback function is committed, and
no success/failure criterion exists yet for any of this. If the user
decides to proceed with B1, the next artifact should be a dedicated
pre-registration document (e.g.
`docs/symbolic_stabilization_population_endogenous_validity.md`) fixing
all of that in writing, before `env/population_cue_validity_env.py` (or
equivalent) is written -- the same discipline every other experiment in
both reports has followed from the start.
