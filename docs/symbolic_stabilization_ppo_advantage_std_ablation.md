# Is PPO's Advantage-Normalization Mechanism Causally Necessary for the Growth Anomaly?

**Status: pre-registered, no data collected yet.**

## Motivation

Section 7.35 found that PPO's raw (pre-normalization) advantage-batch
standard deviation is significantly smaller at N=3 than N=1 at every
checkpoint, and reasoned that since PPO divides each batch's advantages by
this quantity before applying them as the policy-gradient update, a smaller
raw std at higher N mechanically produces a larger normalized update --
identifying this as the likely driver of the growth anomaly (Sections
7.30-7.34: PPO's second-symbol effect *grows* rather than shrinks with N,
unlike every other architecture/hyperparameter in this report).

**This evidence is observational, not causal.** Section 7.35 shows the raw
std differs between N=1 and N=3 and offers a mechanical argument for why
that difference *would* amplify the update; it never actually intervenes on
the std to check whether removing the N-dependent difference removes the
anomaly. A confound is not ruled out: something else could differ between
N=1 and N=3 training (the critic was already checked and ruled out in
7.35; the raw advantage magnitudes before normalization, the reward
composition, or something in the clipped-surrogate ratio untouched by any
probe in this chain) that happens to correlate with the std difference
without being caused by it.

`agents/ppo_agent.py::PPOAgent` now accepts an optional `fixed_adv_std`
constructor parameter (added for this experiment): when set, every
`update()` call normalizes advantages by this fixed value instead of each
rollout block's own empirical std. `None` (the default) preserves prior
behavior exactly, verified by the existing test suite plus two new tests
(`tests/ppo_agent_test.py`) confirming the parameter has no effect when
unset and does control update magnitude in the predicted direction when
set.

## What this tests

Pins **both** N=1 and N=3 to the identical fixed normalization divisor,
**0.2313** -- the grand mean of N=1's own empirically observed `adv_std`
across all 3 checkpoints and 30 seeds in Section 7.35's already-committed
data (`results/symbolic_stabilization_ppo_gae_lambda_critic_and_advantage_trajectory_checkpoint.csv`,
computed before this experiment's own data collection). This value is
chosen, not arbitrary (e.g. 1.0), specifically to keep the update regime
close to what N=1 already uses by default, isolating exactly the one
channel in question: whether each condition's own empirical std,
specifically, is what drives the differential amplification.

Entirely fresh data is collected for both conditions (not a reuse of
S26/S28's checkpoints, since pinning the divisor is a materially different
agent configuration from either prior run): 30 seeds each, fully disjoint
seed base (`80_000_000` for N=1, `81_000_000` for N=3), reusing
`MultiSymbolPPOAgentWrapper`'s rollout/environment logic from
`experiments/symbolic_stabilization_ppo_gae_lambda_interference_experiment.py`
via a local subclass that passes `fixed_adv_std=0.2313` through to
`PPOAgent`, otherwise identical hyperparameters (`gae_lambda=0.0`,
`cue_validities=[0.95]*N`, target_symbol=0, same block/episode structure).

## Primary analysis

Three pre-registered tests, Holm-corrected as one family (matching the
precedent set by Section 7.32/S27's own-effect-plus-interference family):

1. **`ablation_N1_own_effect`**: N=1 decorrelate_0 vs. N=1 naive_0
   (total-episode-matched), both with the fixed divisor. Manipulation
   check: does the pinned-divisor agent still show PPO's baseline
   single-symbol persistence effect at all?
2. **`ablation_N3_own_effect`**: N=3 decorrelate_0 vs. N=3 naive_0, both
   with the fixed divisor. Manipulation check: same question at N=3.
3. **`ablation_interference_N3_vs_N1`** (the test this experiment exists
   for): N=3 decorrelate_0's magnitude vs. N=1 decorrelate_0's magnitude,
   both with the fixed divisor. Does the growth anomaly survive once the
   N-dependent std difference is removed as a channel?

## Reading rules (fixed in advance)

- **Both manipulation checks significant and correctly signed, and
  `ablation_interference_N3_vs_N1` is *not* significant, or significant in
  the shrinking/standard direction (N=3 magnitude <= N=1's)**: the
  advantage-std channel is causally necessary for the growth anomaly --
  pinning it equal across conditions removes (or reverses) the anomalous
  growth. This would upgrade Section 7.35's mechanism from "identified,
  observationally" to "confirmed, causally," the strongest claim available
  for this chain.
- **Both manipulation checks significant, but `ablation_interference_N3_vs_N1`
  remains significant in the growing direction, comparable in magnitude to
  the original unablated N=1-vs-N=3 comparison (direct computation from
  Sections 7.30/7.32's own committed checkpoints: d=2.670, t=10.168,
  p=1.67e-14, means 0.009094 vs. 0.057448)**: the advantage-std channel is
  not sufficient on its own -- something else drives the anomaly, and the
  std difference identified in Section 7.35 is at most a correlate. This
  would be reported as a genuine falsification of the causal reading, not
  softened.
- **A result in between** (e.g. `ablation_interference_N3_vs_N1` significant
  but at a visibly smaller magnitude than the original, or non-significant
  without clearly reversing sign): reported as partial support -- the
  advantage-std channel contributes but does not fully account for the
  anomaly, with the residual flagged as still unexplained.
- **Either manipulation check fails** (not significant or wrong-signed):
  the pinned-divisor agent's behavior has changed in some other
  way that makes the interference comparison uninterpretable; diagnosed
  before any claim is made about the causal question.

## What this does not test

This isolates one specific, well-defined quantity (the per-batch
normalization divisor) and tests it causally at one fixed value shared by
both conditions. It does not test *why* the raw advantage std is smaller at
higher N in the first place (Section 7.35's own stated open question), nor
does it rule out a role for the clipped-surrogate ratio or entropy bonus,
neither of which any experiment in this chain has instrumented directly.
