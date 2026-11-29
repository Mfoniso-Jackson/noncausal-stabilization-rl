# Symbolic Stabilization: Does Persistence Ever Fully Extinguish? Pre-Registration

Written and committed before any results from this experiment exist.
Direct continuation of an explicitly left-open result in the companion
report: `docs/research_report.md` Section 7.2 states that `linear_raw`'s
decorrelate arm "remain[s] censored at the full 30-block observation
window (extinction half-life never reached)" at the standard
1500-episode post-intervention budget. This experiment asks the question
that result left open: given substantially more post-intervention
training, with the cue never becoming predictive again, does
`proxy_dependence` eventually decay to the naive-control floor, or does
it plateau at a persistently-elevated, stable equilibrium? This is the
most direct, concretely-motivated operationalization available of the
broader "can an agent revise a stabilized non-causal association, given
enough opportunity" question (RQ5 in the original research directive
this project responds to), using the same forced decorrelation
intervention already validated throughout this project rather than a
new, less-tested revision mechanism.

## What this tests

Whether the single-symbol persistence effect (`linear_raw`, `v=0.95`) is
a genuinely stable equilibrium or an eventually-resolving slow
transient, by extending the post-intervention training budget to 10x the
standard length (15,000 episodes instead of 1,500) and tracking
`proxy_dependence` at regular checkpoints throughout, for both the
decorrelate and a budget-matched naive arm.

## Design

- Environment: `env/cue_validity_env.py::CueValidityEnv`, `cue_phase =
  target_phase = 4`, `cue_validity = 0.95` (the single-symbol case; no
  multi-symbol interference is introduced here, to isolate the
  extinction-timescale question from the already-established
  capacity-sharing question).
- Agent: `linear_raw` (`agents/dqn_agent.py::DQNAgent`), identical
  hyperparameters to every other use of this condition in this project.
- 15 seeds, same 3000-episode acquisition budget as every prior
  experiment using this condition.
- Post-intervention budget extended to **15,000 episodes** (10x
  standard), in 50-episode blocks (300 blocks total, vs. the standard
  30), for both arms:
  - `decorrelate`: acquisition, then `env.decorrelate()`, continued
    training for the full extended budget.
  - `naive`: fresh agent, decorrelated environment from episode 1,
    trained for the same extended 15,000-episode budget (matching the
    decorrelate arm's post-intervention length exactly, as this
    project's established naive-control convention already does for
    `linear_raw`/DQN-style agents).
- `proxy_dependence` recorded at every block (300 checkpoints) for both
  arms, not just at the final block, so the full decay trajectory is
  visible, not only an endpoint.

## Metrics

`proxy_dependence` (primary), `extinction_half_life` (secondary,
`metrics/cue_validity.py`, already defined and tested: first block index
whose value falls to half the acquisition-end baseline or below), applied
now over a 10x longer observation window specifically to test whether it
remains censored or finally resolves.

## Success / failure criteria (fixed before data collection)

1. **Does the decorrelate arm's `proxy_dependence` reach the naive
   arm's level by the end of the extended budget?** Tested via
   `compare_groups` on the final-block values, both arms at their full
   15,000-episode budget. A non-significant difference (p >= 0.05) at
   this budget would indicate the effect fully resolves given enough
   time; a persisting significant difference would indicate a stable,
   non-vanishing equilibrium even at 10x the originally-studied horizon.
2. **Does `extinction_half_life` remain censored** (reach the full
   300-block window without the decorrelate arm's value falling to half
   its acquisition-end baseline)? Reported directly, not Holm-corrected
   (a single descriptive quantity, not a hypothesis test in the sense
   used elsewhere in this project).

No direction is predicted in advance for criterion 1; both outcomes are
genuinely informative and neither is treated as a null result to be
explained away.

## What would change this plan after the fact

Nothing above will change after results are inspected, following the same
discipline as every prior pre-registration in this project.

## Result

**By the primary, trusted metric, persistence fully resolves given
enough time. Paper 1's censored result was a slow transient, not a
permanent equilibrium.** At episode 15,000 post-intervention (10x the
originally-studied budget), the decorrelate arm's `proxy_dependence`
(0.0084) is statistically indistinguishable from the naive arm's
(0.0065): t=1.338, p=0.192, Cohen's d=0.506 (small-to-moderate, and not
significant). Criterion 1 is met: persistence is not a stable,
non-vanishing equilibrium at this validity/representation/budget
combination; it eventually decays to the naive-control floor, just much
more slowly than the originally-studied 1,500-episode window could
reveal.

**But the secondary metric tells a different, more complicated story,
reported in full rather than omitted because it complicates a clean
narrative.** `extinction_half_life` (based on CDS) remains censored for
all 15/15 seeds, exactly as at the original budget -- but not simply
because CDS decays too slowly to reach the threshold. Checking the full
trajectory: mean CDS *rises* from 0.560 (acquisition end) to 0.647 by
episode 7,500 post-intervention, then plateaus there (0.649 at episode
12,500, 0.647 at episode 15,000) -- moving away from, not toward, the
acquisition baseline, and never approaching it from either direction.
This is consistent with, and does not contradict, this project's
already-established position that CDS has a proven structural
limitation (`docs/research_report.md` Section 6, Section 10.1) and
`proxy_dependence` is the primary, trusted metric specifically because
of cases like this one. This result is not separately diagnosed here
(the mechanism behind CDS's specific post-intervention rise is not
investigated); it is reported as a further, concrete illustration of why
this project has not relied on CDS as a persistence metric since early
in its history.

**Net reading**: the specific, concrete question this experiment set out
to answer -- is the single-symbol persistence effect a genuinely stable
equilibrium or an eventually-resolving transient -- has a clear answer by
the metric this project actually trusts: it resolves, given roughly an
order of magnitude more post-intervention training than this project's
standard budget. This answers the "spontaneous revision" question (RQ5)
in its most direct, already-validated-machinery operationalization: yes,
revision happens, given a forced (not spontaneous in the strictest
sense) intervention and enough subsequent time, without requiring any
new mechanism beyond continued training under the existing decorrelated
environment.
