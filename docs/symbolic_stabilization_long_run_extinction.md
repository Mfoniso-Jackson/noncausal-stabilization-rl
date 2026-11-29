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
