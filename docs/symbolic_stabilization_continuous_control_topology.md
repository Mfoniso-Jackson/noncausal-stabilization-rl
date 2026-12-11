# A Structurally Distinct Environment: Continuous Hidden State, Observation, and Action

## Background

Mission playbook Tier 3 item 10 calls for "a third, structurally distinct
environment (continuous control, or a different reward topology)". The
reward-topology half is done (`docs/symbolic_stabilization_multistep_causal_topology.md`,
`docs/symbolic_stabilization_report.md` Section 7.36). This experiment is
the continuous-control half: every prior environment in both reports is
discrete in state and action; this one is continuous in hidden state,
observation, and action, with no overlap in mechanism beyond the shared
non-causal-cue, decorrelate-intervention design this project's whole
measurement framework depends on.

## Environment and agent

`env/continuous_control_cue_env.py::MultiSymbolContinuousControlEnv`.
`hidden_state` ~ Uniform(-1, 1) per episode; each symbol's cue is
`hidden_state + Gaussian(0, noise_std(validity))`, with `noise_std`
ranging from 0.05 (validity=1) to 3.0 (validity=0); the one action is a
continuous scalar in [-1, 1]; reward is `-(action - hidden_state)^2`.
Episodes are one step (observe cue(s), act, done) -- there is no
multi-step credit-assignment problem once both state and action are
continuous, so the multi-phase structure of every other environment in
this project collapses to a single decision, by design.

`agents/continuous_policy_agent.py::ContinuousPolicyAgent`: new,
minimal infrastructure (none of this project's existing agents handle
continuous actions) -- a Gaussian policy (tanh-bounded mean, externally
annealed fixed std, not learned) with a value baseline, updated by
batched REINFORCE-with-baseline (gradients averaged over a block of
episodes before each optimizer step). Both design choices (externally
annealed std instead of a learned one; batched rather than per-episode
updates) were found necessary by direct experimentation reported in that
module's own docstring: a learned std collapsed before the mean
converged, after which single-episode gradient noise drifted the
near-deterministic mean toward the action boundary even for the naive
baseline, whose correct policy is a constant near zero.

## Persistence metric

The continuous analog of `proxy_dependence`: **action sensitivity**, the
absolute difference in the policy's deterministic mean action when the
target symbol's cue is set to +1 versus -1 (every other symbol's cue held
at 0, the neutral/uninformative value), read via `agent.mean_action`.
Where `proxy_dependence` asks "does the policy's discrete choice still
depend on the cue's presence," action sensitivity asks "does the
policy's continuous output still depend on the cue's value" -- the same
underlying question (has decorrelation actually erased the cue's
influence on behavior), expressed for a continuous action.

## Hyperparameters (fixed by direct experimentation before any seeds counted toward this pre-registration; see scratch exploration, not part of the committed results)

- `cue_validities = [0.95]` for N=1, `[0.95, 0.95]` for N=2 (target
  symbol 0 decorrelated in both; symbol 1 stays fully valid throughout
  N=2's intervention phase).
- Acquisition: 100 blocks x 32 episodes (3200 episodes total), std
  annealed geometrically from 0.6 to 0.1 across the 100 blocks.
- Intervention: 50 blocks x 32 episodes (1600 episodes total), fixed
  std=0.1, `decorrelate(symbol_id=0)` applied at the start.
- Naive-matched control: a fresh agent, trained for the same 50
  intervention blocks against the already-decorrelated environment from
  initialization, fixed std=0.1 -- identical convention to every other
  experiment in this project.
- `lr=0.01`, `hidden_size=16` (the agent's defaults).
- 30 seeds per condition.

## Hypotheses and design

Three pre-registered tests, Holm-corrected as one family (mirroring
S18/S26 and the reward-topology experiment):

1. `N1_own_effect`: decorrelate-N1 vs. naive-N1 action sensitivity
   (one-sided: decorrelate > naive).
2. `N2_own_effect`: decorrelate-N2 vs. naive-N2, same direction.
3. `interference_N2_vs_N1`: decorrelate-N2 vs. decorrelate-N1 (two-sided
   -- no directional claim pre-registered, consistent with the
   reward-topology experiment's own reasoning: this is a new
   environment and agent family with no prior basis for predicting
   growth vs. shrinkage).

## Reading rule

Identical structure to the reward-topology pre-registration:

- Both own-effect tests significant and in the predicted direction: the
  single-symbol persistence effect replicates under continuous control.
- `interference_N2_vs_N1` significant and shrinking: matches the
  standard direction found by every environment/architecture tested in
  this report except PPO at `gae_lambda=0.0`.
- `interference_N2_vs_N1` significant and growing: a second instance of
  the PPO growth-anomaly pattern, in a continuous-action setting --
  would motivate a dedicated follow-up, not pursued here.
- `interference_N2_vs_N1` not significant: a clean null at this seed
  count, not evidence of absence.
- If either own-effect test is not significant, `interference_N2_vs_N1`
  is reported but not treated as the experiment's finding, following
  this report's standing precedent (e.g. Section 7.21).

## What this does not test

Whether a full PPO-style or value-based continuous-control algorithm
(e.g. DDPG, SAC) shows a different pattern than this minimal
REINFORCE-with-baseline agent; any N > 2; the companion report's
single-symbol-only continuous-control baseline in isolation (this
experiment's N=1 own-effect test serves that role directly, since there
is no prior single-symbol continuous-control result to replicate).
