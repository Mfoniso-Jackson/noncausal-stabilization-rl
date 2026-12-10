# PPO Entropy-Coefficient Sweep: Can a Hyperparameter Produce a Detectable Single-Symbol Baseline?

## Status
Pre-registered. No data collected yet.

## Motivation

`docs/research_report.md` Section 13.2 item 5 proposes "a systematic PPO
hyperparameter sweep (learning rate, clip range, GAE lambda, entropy
coefficient) beyond the single default configuration." Separately,
`docs/mission_playbook.md` Tier 3 item 9 (capacity-sharing interference
on an on-policy algorithm) is explicitly blocked: PPO's own single-symbol
persistence effect is a clean null at the default configuration
(Section 7.9, `docs/cue_validity_ppo.md`), so there is no real
single-symbol baseline for a multi-symbol interference test to act on.

Section 7.9's own diagnosis names a specific mechanism for that null:
PPO's actor logits are shaped only by the policy-gradient objective,
which has no force preserving cue-conditioned differences once the
policy's entropy collapses toward zero (the dominant action's advantage
saturates and the policy becomes near-deterministic). This picks out
one hyperparameter as the most directly implicated, rather than treating
"sweep four hyperparameters" as an undirected search: the entropy
coefficient (`entropy_coef` in `agents/ppo_agent.py::PPOAgent`, default
`0.01`) is the one term in PPO's loss that explicitly resists entropy
collapse. Raising it should slow or prevent the collapse the diagnosis
identifies as the cause of the null.

This is a genuine two-sided empirical question, not a predetermined
win: raising `entropy_coef` enough to prevent collapse could preserve a
detectable cue-conditioned signal, but pushed far enough it instead
forces the policy toward uniform-random action selection everywhere,
which would wash out the same signal for an unrelated reason (a uniform
policy carries no cue-conditioned information to detect, collapsed or
not). A working value, if one exists, is not guaranteed to sit inside
any particular range tested here.

## What this tests

Does raising PPO's entropy coefficient, alone, produce a single-symbol
persistence effect distinguishable from the existing default-configuration
null?

This directly addresses the entropy-coefficient component of
`docs/research_report.md` Section 13.2 item 5, and -- if any cell below
shows a real effect -- supplies exactly the "on-policy algorithm with a
real single-symbol effect" that `docs/mission_playbook.md` Tier 3 item 9
is blocked on, making the actual multi-symbol interference question
testable for the first time with PPO.

## Design

Reuses the existing, already-validated single-symbol (`N=1`)
total-episode-matched design from `docs/cue_validity_ppo.md`'s "Total-
episode-matched retest" unchanged in every respect except
`entropy_coef`: same environment (`CueValidityEnv` via
`experiments.cue_validity_proxy_dependence_experiment.make_env`), same
acquisition budget (800 episodes, fixed from Section 7.9's own
diagnostic run, not re-tuned here), same intervention/total budget
(1500 / 2300 episodes), same block size (50), same metric
(`proxy_dependence`, read via `read_metrics`), same two validity levels
(0.5, 0.95).

Two new `entropy_coef` levels are tested, both above the default
(`0.01`): **0.05** (5x default) and **0.1** (10x default). The default
itself is not rerun; Section 7.9's own n=30 result (`decorrelate` vs.
`naive_total_matched`, both null at every validity level) is the
already-established reference point this experiment compares against
descriptively, not re-collected.

For each of the 2 entropy levels x 2 validity levels (4 cells), 15 fresh
seeds (not reused from any prior PPO experiment; seed base
`30_000_000 + entropy_index*10_000 + validity_index*1_000 + seed`, fully
disjoint from every existing PPO seed range in this repository):

- **`decorrelate` arm**: `PPOAgent(feature_dim=6, seed=seed,
  entropy_coef=<level>)`, trained for 800 acquisition episodes, then the
  cue is decorrelated and training continues for 1500 intervention
  episodes. Final `proxy_dependence` is read after intervention.
- **`naive_total_matched` arm**: a fresh `PPOAgent(feature_dim=6, seed=
  seed+1_000_000, entropy_coef=<level>)` trained for the full 2300
  episodes entirely in the already-decorrelated environment -- the same
  total-episode-matched control Section 7.9 established as the
  methodologically correct comparison for this algorithm (its readout
  is training-length-dependent via entropy collapse, so an
  intervention-length-matched control would reintroduce that confound).

Final policy entropy (`metrics.cue_validity.policy_entropy` on the
cue-present probe logits) is recorded for both arms at both checkpoints
as a diagnostic, descriptive measure of whether raising `entropy_coef`
actually prevented the collapse the mechanism names -- not part of the
formal hypothesis test, but necessary to interpret a null result
(a null at a higher `entropy_coef` is only informative about this
mechanism if entropy did not, in fact, stay elevated).

## Primary analysis

For each of the 4 cells (entropy_coef in {0.05, 0.1} x validity in
{0.5, 0.95}): two-sided t-test and Cohen's d, `decorrelate` vs.
`naive_total_matched`, on `abs(final_proxy_dependence)`, exactly as
Section 7.9's own retest and total-matched experiments computed it.
Holm-Bonferroni correction applied across all 4 cells as one family
(this is a single pre-registered sweep, not four independent
experiments).

**Fixed success criterion, stated before data collection**: at least one
of the 4 cells shows a significant (post-Holm-correction) difference in
the predicted direction (`decorrelate` mean > `naive_total_matched`
mean) -- this would mean a working `entropy_coef` configuration exists
and `docs/mission_playbook.md` Tier 3 item 9 is no longer blocked by "no
non-null on-policy baseline." If no cell survives correction, this
specific hyperparameter is ruled out as the fix (not hyperparameter
tuning in general -- only entropy_coef in the two tested ranges), and
item 9 remains blocked.

## What this does not test

This does not test the other three hyperparameters item 5 names
(learning rate, clip range, GAE lambda) -- those remain open if this
result does not resolve the question. It does not itself run the
multi-symbol interference test; that is a necessary follow-up only if
this experiment finds a working configuration. It does not revisit
Section 7.9's own default-configuration result, which stands as already
established at n=30.
