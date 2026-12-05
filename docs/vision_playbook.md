# Vision Playbook

The mission playbook (`docs/mission_playbook.md`) is the map for the
next move: methodology, discipline, a prioritized backlog. The project
management playbook (`docs/project_management_playbook.md`) is how a
backlog item actually gets executed: lifecycle, sizing, continuity, a
live status board. This document is the horizon that backlog is walking
toward. Read it when
picking tactical roadmap items feels directionless, or before deciding
whether a new, bigger idea belongs on the roadmap at all. It should
change rarely -- only when the project's actual ambition shifts, not
every time a new experiment finishes.

## 1. The Arc

Every phase of this project has answered a narrower, honestly-scoped
question than the field's big, unscoped one, and earned the right to
widen scope only through replication and evidence -- never by analogy
or by assertion. That discipline is itself part of the vision, not a
constraint on it (Section 4 returns to this).

- **Phase 1** (`docs/research_report.md`): does a single agent develop
  and keep a behavioural dependence on one non-causal cue, under one
  intervention, in one environment family? Answered, narrowly and
  precisely: yes, under function approximation, graded by capacity and
  coordinate access, governed by a gradient-asymmetry mechanism, absent
  under tabular representation, and categorically different again for
  an on-policy actor-critic readout than for a value-based one.
- **Phase 2** (`docs/symbolic_stabilization_report.md`): does
  persistence on one symbol depend on how many *other* independently-
  valid symbols are concurrently competing for the same learning
  system's limited capacity? Answered, with a clean power-law dose-
  response, a mechanistic model that holds on the axis it was built
  from and fails informatively off it, a six-experiment chain that
  traced an architecture-level puzzle all the way down to a specific
  optimizer component, and -- newest -- a first, small-scale look at
  whether any of this survives contact with a population of
  interacting agents rather than one.
- **What Phase 2 has already started, deliberately small**: the
  population/endogenous-validity pilots (P1, P2) are this project's
  first genuine step off the single-agent axis, built and validated at
  20 agents specifically so the new statistical machinery (run-level,
  not agent-level, statistics; a population-level naive control) could
  be checked by hand before it is ever trusted at a scale where it
  could not be.

The shape of the arc is: **earn generality one validated step at a
time**, each step small enough to fully falsify, each one widening what
the next step is allowed to assume.

## 2. What Success Looks Like, By Horizon

### Near horizon -- already in motion, a validated-machinery extension away

Everything here reuses infrastructure this project has already proven
works; the mission playbook's Tier 1/2 roadmap items are the concrete
path. Success looks like: the optimizer-isolation chain resolved all
the way to a per-weight mechanism (not just aggregate retention
ratios); the mechanistic model extended with a role-asymmetric salience
term and an uncertainty mechanism, so it stops failing its own held-out
predictions; the population pilots' one live lead (lower equilibrium
validity with a real companion present) chased down with a
purpose-built test instead of left as a byproduct.

### Mid horizon -- new but foreseeable, the next order of magnitude

This is where the roadmap's Tier 3 items point, and where real new
infrastructure, not just more seeds, is required:

- **Population scale beyond a 20-agent validation pilot.** The
  ecosystem scoping document (`docs/symbolic_stabilization_multiagent_ecosystem_scoping.md`)
  is explicit that this is "a separate, much larger research program,"
  not a natural increment -- correlated-agent statistics, selection
  effects from population turnover, and genuinely emergent (not merely
  population-level-measured) cue validity would all need their own
  validated machinery, the same way P1/P2 validated run-level
  statistics before trusting them.
- **Algorithmic breadth that actually tests the open questions.** A
  mechanistically different on-policy algorithm with a real
  single-symbol baseline effect (closing Future Research item 3
  properly, not leaving it "inapplicable"); a third, structurally
  distinct environment (continuous control, a different reward
  topology) to find out whether this project's findings are about
  *this* environment family or about function-approximation learning
  more generally.
- **A unified account, not a growing list of separately-isolated
  factors.** Capacity, representation, optimizer dynamics, outcome
  uncertainty, and symbol count have each been isolated one at a time.
  The mid-horizon version of this project has a single model (or a
  small, named family of them) that predicts the *interaction* of
  these factors, not just each one's marginal effect -- the honest gap
  Section 7.24's mechanistic model already names (no role-asymmetry
  term, no uncertainty mechanism) is the first piece of this.

### Far horizon -- the discipline exported beyond this repository

This is the ambition that gives the whole project its stated reason for
existing (`docs/research_report.md` Section 2; `docs/symbolic_stabilization_report.md`
Section 13): not that GridWorld findings transfer to production systems
by analogy, but that the *measurement discipline* built here --
pre-registered acquisition/intervention/naive-control triplets, naive
and floor controls that separate a real effect from a measurement
artifact, cross-environment and cross-architecture replication before
generalizing, explicit multiple-comparison policy, and transparent
reporting of every null, near-miss, and confound -- is exactly the kind
of rigor a behavioural-robustness or distribution-shift evaluation of a
much larger adaptive system needs, regardless of its scale. Success at
this horizon does not look like a bigger GridWorld; it looks like this
project's specific instruments (or direct descendants of them) being
used to ask the same falsifiable questions about systems this project
cannot itself touch -- and the connections already drawn in Section
13.1 (superposition, RLHF reward hacking, optimizer effects on
continued fine-tuning, mixture-of-experts cross-task leakage, knowledge
editing and unlearning verification, grokking) are the concrete,
specific claims that a legitimate extension would have to go test, not
general analogies to rest on.

## 3. Why This Matters Beyond GridWorlds

This project's two reports already make this case directly; this
section is a pointer, not a restatement, so the claim stays anchored to
where it was actually argued:

| Connection | Where it's made |
|---|---|
| Behavioural-robustness / distribution-shift evaluation discipline generally | `docs/research_report.md` Section 2, Section 12 |
| RLHF reward hacking: does a patched shortcut actually go away, or just look fixed on a short budget? | `docs/symbolic_stabilization_report.md` Section 13.1, grounded in Section 7.10's long-run extinction result |
| Superposition and feature interference in mechanistic interpretability | Section 13.1, grounded in the multi-symbol dose-response (Sections 7.2-7.8) |
| Optimizer choice and what survives continued fine-tuning | Section 13.1, grounded in the optimizer-isolation chain (Sections 7.16-7.18, 7.26) |
| Mixture-of-experts cross-task leakage through shared parameters | Section 13.1, grounded in the attention-architecture confound (Section 7.13) and its fix (Section 7.14) |
| Knowledge editing, machine unlearning, and contradictory success metrics | Section 13.1, grounded in Section 7.10's CDS-vs-proxy_dependence disagreement |
| Grokking and delayed generalization | Section 13.1, grounded in Section 7.10's slow-transient finding |

Each of these is stated in the source material as a *connection*, at
the level of a shared, specific, named mechanism or failure mode -- not
a claim that this project's numbers transfer. That distinction is load-
bearing for the whole vision, not a hedge to get past a reviewer:
losing it would turn a real, earned contribution into an inflated one.

## 4. What This Vision Explicitly Refuses

A vision document that only lists ambitions is missing half of what
makes this project's ambition credible. These refusals are as much
part of the vision as Section 2's horizons:

- **Never claim transfer to LLMs or production systems without earned
  replication.** Every "connections to LLM research" claim in this
  project is phrased as a shared mechanism worth testing, never as
  evidence that it holds there. A future session tempted to strengthen
  this phrasing for a pitch should not.
- **Never scale before the methodology that would make scale
  meaningful is validated small first.** The population pilots'
  deliberate 20-agent, two-step build (validate run-level statistics
  and a population-level naive control at P1's scale, *then* layer the
  multi-symbol mechanism on top at P2) is the template. Jumping straight
  to a large population run without that validation step would produce
  numbers nobody could trust, however exciting the scale sounded.
- **Never let ambition loosen pre-registration discipline.** A bigger
  question is not a reason to skip writing success criteria before
  collecting data, to skip a naive control, or to round a near-miss up
  to a finding. The mission playbook's Section 2 discipline binds the
  far horizon exactly as tightly as it binds the next small experiment.
- **Never treat "a separate, much larger research program" as a quick
  follow-up.** The ecosystem-scoping document's own phrase for the
  billions-of-agents question is the standing caution against
  underestimating what the mid/far horizons actually require.

## 5. How the Roadmap Serves the Vision

The mission playbook's prioritized roadmap is not a disconnected to-do
list; each tier is this vision's near/mid horizon made concrete:

- **Tier 1-2** (per-weight trajectory inspection, PPO seed top-ups, the
  mechanistic model's missing terms, the population pilots' live lead)
  are the near horizon: validated-machinery extensions that close
  specific, already-identified gaps.
- **Tier 3** (a real on-policy baseline for capacity-sharing, a third
  environment, a systematic PPO sweep, true population/ecosystem
  scale) is the mid horizon: new infrastructure, each piece scoped
  deliberately small before it is trusted at the next size up.
- **Tier 4** (external pre-registration timestamping) is part of what
  makes the far horizon's "discipline exported beyond this repository"
  claim credible in the first place -- reproducibility infrastructure
  is not separate from the scientific ambition, it is what the far
  horizon is actually made of.

When a new idea shows up that is not already on the mission playbook's
roadmap, place it by asking which horizon it serves, whether it needs
new infrastructure the ecosystem-scoping precedent says to validate
small first, and whether it can be stated as a connection to test
rather than a transfer to assert. If it survives those three questions,
it belongs on the roadmap; update `docs/mission_playbook.md`, not this
file, to track it.
