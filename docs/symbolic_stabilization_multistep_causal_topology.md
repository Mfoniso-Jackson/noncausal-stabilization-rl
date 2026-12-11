# A Structurally Distinct Environment: Multi-Stage, Partial-Credit Reward Topology

## Background

Mission playbook Tier 3 item 10 calls for "a third, structurally distinct
environment (continuous control, or a different reward topology)" --
every experiment in both reports so far uses one of two environment
families (`env/cue_validity_env.py` / `env/cue_validity_grid_env.py` and
their multi-symbol variants), and both share the same reward topology:
one decision point, one causal action, reward delivered in full or not at
all at that single point. This experiment builds the reward-topology half
of item 10 (the continuous-control half is a separate, larger effort with
its own pre-registration) and asks the field's two most basic questions
about it fresh: does the single-symbol persistence effect (own-effect)
replicate at all, and does capacity-sharing interference (a second,
concurrently-valid symbol shrinking or growing the first symbol's
persistence) replicate, in an environment where the agent must solve the
same causal credit-assignment problem twice per episode, at two
temporally-separated checkpoints, each independently paying out half the
total reward.

## Environment

`env/multi_step_causal_env.py::MultiStepCausalEnv`. Default configuration:
`checkpoint_phases=(4, 8)`, `cue_phase=checkpoint_phases[0]=4` (the cue
must be observed in the same step as the decision it informs, for a
memoryless agent -- exactly the `cue_phase == target_phase` convention
every other environment in this project already uses), `reward_per_checkpoint=0.5`,
`reward_noise=0.0`, `step_penalty=-0.002`. Every other convention (shared
hidden_state, non-causal cue vocabulary, decorrelate()/reverse() semantics)
is identical to `MultiSymbolCueValidityEnv`. The agent sees the cue and
makes its first causal decision in the same step; it then continues,
without further cue information, to the second checkpoint -- the part of
the episode that makes this topology structurally different. Persistence
is probed at the first checkpoint phase, exactly as every other
environment probes at its single decision point.

## Hypotheses and design

Mirrors S18/S26's own-effect-plus-interference design (`docs/symbolic_stabilization_ppo_architecture_experiment.py`'s pre-registration lineage), using the DQN-style linear agent (`agents/dqn_agent.py::DQNAgent`) at this lineage's established hyperparameters (identical to `symbolic_stabilization_identity_experiment.py`: `lr=0.015, gamma=0.95, replay_size=8000, batch_size=32, target_update=50, train_frequency=4`), since this is a discrete-state, discrete-action environment with no architecture-specific claim being tested here.

- `cue_validities = [0.95]` for N=1, `[0.95, 0.95]` for N=2 (target symbol 0 decorrelated in both; symbol 1 stays fully valid throughout N=2's intervention phase, matching the capacity-sharing design).
- Acquisition: 3000 episodes, epsilon annealed 1.0 -> 0.04 (same schedule as the identity experiment).
- Intervention: 1500 episodes at fixed epsilon=0.04, decorrelate(symbol_id=0) applied at the start.
- Naive-matched control: a fresh agent trained for the same 1500 intervention episodes against the already-decorrelated environment from initialization (never sees symbol 0 informative), to estimate what persistence should look like with zero acquired bias -- identical convention to every other experiment in this report lineage.
- 30 seeds per condition (own-effect pairs at each N, matching this report's standard seed count for a fresh pre-registration, not a top-up).
- Metric: `|proxy_dependence|` for the target symbol (symbol 0), read via `metrics/cue_validity.py`, probed at `checkpoint_phases[0]` with every other symbol's cue bit held at 0 (absent), following `symbolic_stabilization_identity_experiment.py`'s exact probe construction.

Three pre-registered tests, Holm-corrected as one family (mirroring S18/S26):

1. `N1_own_effect`: decorrelate-N1 vs. naive-N1 (`|proxy_dependence|`, one-sided: decorrelate > naive).
2. `N2_own_effect`: decorrelate-N2 vs. naive-N2, same direction.
3. `interference_N2_vs_N1`: decorrelate-N2 vs. decorrelate-N1 (two-sided -- no directional claim pre-registered, since this is a new environment with no prior basis for predicting growth vs. shrinkage here).

## Reading rule

- Both own-effect tests significant and in the predicted direction: the single-symbol persistence effect replicates in this reward topology.
- `interference_N2_vs_N1` significant and shrinking: interference generalizes in the same direction as every prior tested environment/architecture except PPO at `gae_lambda=0.0`.
- `interference_N2_vs_N1` significant and growing: a second instance of the PPO growth-anomaly pattern, in a different environment and a different algorithm family -- would motivate its own dedicated follow-up, not pursued in this experiment.
- `interference_N2_vs_N1` not significant: no detectable interference in this topology at this seed count -- reported as a clean null, not evidence of absence, consistent with this report's standing convention (e.g. Section 7.21's correctly-null own-effect read as the expected outcome, not a failure).
- If either own-effect test is not significant, `interference_N2_vs_N1` is uninformative regardless of its own result (there is no persistence effect to interfere with) and is reported but not treated as the experiment's finding, following Section 7.21's own precedent for exactly this situation.

## What this does not test

The continuous-control half of item 10 (a separate pre-registration);
whether the *second* checkpoint (not probed here) shows a different
persistence pattern than the first; N=3 or higher; any architecture other
than the linear DQN-style agent.
