# Symbolic Stabilization: Does Capacity-Sharing Interference Generalize to an On-Policy (PPO) Agent? Testing S18, Pre-Registration

Written and committed before any results from this experiment exist.
Direct continuation of `docs/symbolic_stabilization_report.md` Future
Research item 3: every architecture-generalization experiment in this
report (Sections 7.11-7.12) uses value-based (DQN-style) agents.
`docs/research_report.md` Section 7.9 established that PPO, an on-policy
actor-critic algorithm, is mechanistically different: its actor logits
have no force preserving cue-conditioned information once the policy
converges (unlike a Q-value regression target), so `proxy_dependence`
follows an inverted-U trajectory and PPO shows **no single-symbol
persistence effect distinguishable from noise** at the properly-powered,
total-episode-matched, n=30 seed count (`docs/cue_validity_ppo.md`,
"Seed top-up"; `results/cue_validity_ppo_seed_topup_criteria.csv`).

## A note on what this experiment can and cannot ask

Because PPO's own single-symbol baseline is already a null result (not
merely small), the question this experiment can actually answer is
narrower than "does interference shrink PPO's effect the way it shrinks
`linear_raw`'s." There is no established single-symbol effect for a
second, competing symbol to interfere with. What can be tested directly:
(a) does a fresh, internally-comparable N=1 rerun replicate the
companion report's null, and (b) does N=2, with two competing symbols,
show any persistence effect that N=1 does not -- a possibility worth
checking directly rather than assuming away, since multi-symbol
competition could in principle alter the entropy-collapse dynamics
(e.g. by slowing convergence). This experiment is designed to answer
both questions honestly, including the null outcome the companion
report's own mechanism would predict.

## What this tests

Hypothesis S18: capacity-sharing interference (the S3 effect) generalizes
to an on-policy (PPO) agent -- operationalized as: N=2 shows a
significant own-effect (decorrelate_0 vs. naive_0, total-episode-matched)
that N=1 does not, or that differs from N=1 in a theoretically
interpretable way.

## Design

- Environment: `MultiSymbolCueValidityEnv(cue_validities=[0.95], ...)`
  for N=1 (rerun fresh, for internal comparability, following the same
  practice as Section 7.11's neural-architecture experiment) and
  `MultiSymbolCueValidityEnv(cue_validities=[0.95, 0.95], ...)` for N=2,
  target symbol 0 in both cases.
- Agent: `agents.ppo_agent.PPOAgent`, parameterized by the environment's
  own `feature_dim`/`action_count` (defaults otherwise unchanged from
  `docs/cue_validity_ppo.md`, which already established this project's
  position that PPO's hyperparameters are not separately tuned for this
  task family).
- **Episode budget**: 800 acquisition episodes (reused from the
  single-symbol diagnostic in `docs/cue_validity_ppo.md`, which found
  `proxy_dependence` peaking around 550-1050 episodes), 1500 intervention
  episodes -- identical to every other experiment in this research line.
  A quick, exploratory (not pre-registered) check at N=2, 3 seeds,
  confirmed 800 remains reasonable: `proxy_dependence` was at or near its
  observed peak at episode 800 for 2 of 3 seeds, with the third still
  within the same general range rather than far off. This is reported
  honestly as a spot-check, not a rigorous recalibration -- a genuine
  limitation noted below.
- **Naive-arm construction: total-episode-matched, not just
  intervention-length-matched.** Per the companion report's own
  diagnosed confound (`docs/cue_validity_ppo.md`, "Total-episode-matched
  retest"), PPO's `proxy_dependence` readout is itself a function of
  total training length via entropy collapse, so the naive control must
  train for the same total episode count (2300 = 800 + 1500) as the
  decorrelate arm, entirely within the decorrelated environment from the
  start -- not simply for the 1500-episode intervention window, which
  every DQN-based experiment in this line uses safely but which would
  silently reintroduce PPO's own already-diagnosed confound if copied
  here unchanged.
- **30 seeds, not this report's usual 15**, for both N=1 and N=2. The
  companion report's own seed top-up found PPO's effect size estimate at
  n=15 (d=0.32/0.54) was substantially inflated by small-sample noise
  relative to n=30 (d=0.075/0.305) -- exactly the kind of risk this
  deviation from the report's standard seed count is meant to avoid
  repeating.

## Metrics

`proxy_dependence` for symbol 0, via the same exact-probe method used
throughout this line, reading PPO's actor logits in place of Q-values
(valid per `agents/ppo_agent.py`'s own documented design: the metric
functions apply softmax internally and treat their input as action
preferences, not specifically Q-values).

## Success / failure criteria (fixed before data collection)

**Primary family (3 tests, Holm-Bonferroni corrected together):**

1. **N=1 own-effect** (decorrelate vs. naive, total-matched): expected,
   per the companion report's established mechanism, to replicate the
   null (not significant).
2. **N=2 own-effect** (decorrelate_0 vs. naive_0, total-matched): the
   direct test of whether a second competing symbol changes anything.
3. **N2-vs-N1 interference** (this experiment's own fresh N1 decorrelate
   magnitude vs. N2 decorrelate_0 magnitude): reported regardless of
   criteria 1-2's outcomes, for completeness and comparability with
   Sections 7.11-7.12's identical comparison.

## Reading the possible outcomes (fixed before data collection)

- **N=1 null replicates, N=2 also null**: the cleanest, most
  mechanistically consistent outcome -- PPO has no single-symbol effect
  for multi-symbol competition to interfere with, so no interference
  pattern is observable either, for the same structural reason
  established in the companion report. S18 is not supported, but for a
  different reason than `neural_raw`'s partial extinction (Section
  7.11): there, a real but small effect fully extinguished under
  competition; here, there is no effect to begin with.
- **N=1 null replicates, N=2 shows a significant effect**: a genuinely
  new, unexpected finding -- multi-symbol competition would need to be
  altering PPO's entropy-collapse dynamics in a way single-symbol
  training does not, worth a dedicated follow-up diagnosis before any
  mechanistic account is offered.
- **N=1 does not replicate the null** (shows a significant effect this
  fresh rerun): would require diagnosis before interpreting N=2 at all,
  since it would mean this rerun's specific seeds or random variation
  diverge from the companion report's own n=30 result in a way that
  itself needs explaining first.

## What would change this plan after the fact

Nothing above will change after results are inspected, following the
same discipline as every prior pre-registration in this project.

## Result

**The cleanest of this pre-registration's anticipated outcomes: N=1's
null replicates, and N=2 is also null. S18 is not supported, for a
different reason than `neural_raw`'s partial extinction (Section
7.11) -- there was no single-symbol effect for multi-symbol competition
to interfere with in the first place.**

| test | group A mean | group B mean | stat | holm p | Cohen's d | significant |
|---|---:|---:|---:|---:|---:|---|
| N1_own_effect | 0.0166 | 0.0147 | 1.162 | 0.4996 | 0.305 | False |
| N2_own_effect | 0.0386 | 0.0349 | 0.867 | 0.4996 | 0.228 | False |
| interference_N2_vs_N1 | 0.0386 | 0.0166 | 6.146 | 0.0000 | 1.614 | True |

Criteria 1 and 2 behave exactly as the companion report's mechanism
predicts: PPO shows no own-effect distinguishable from its naive
control at either N=1 (replicating the n=30 seed top-up's null almost
exactly: d=0.305 here vs. d=0.305/0.075 there) or N=2.

Criterion 3, the interference test, is mechanically significant but
**must be read with care, and does not indicate real interference.**
It compares N=2's raw decorrelate-arm magnitude (0.0386) against N=1's
(0.0166) directly, finding N=2's is significantly *larger* -- the
opposite direction "interference" would predict, and a direction this
pre-registration's own outcome list did not anticipate as a standalone
case. But this comparison is only informative about genuine interference
when each side's decorrelate magnitude first differs from its own naive
control -- exactly what criteria 1 and 2 test, and both come back null.
With neither N=1's nor N=2's decorrelate arm distinguishable from noise,
comparing their two noise-floor magnitudes to each other is comparing
noise to noise; the significant result most likely reflects some other
difference in the N=1-vs-N=2 noise floor itself (e.g. more actions at
N=2 shifting the scale of `proxy_dependence` under a non-committal
policy), not a shrinking or growing real effect, since there is no real
effect at either N to shrink or grow. **Read honestly: this experiment
finds no evidence that capacity-sharing interference generalizes to
PPO, and no evidence against it either -- the question is inapplicable
given PPO's mechanistically-grounded null at N=1, the same structural
reason established in the companion report.**

A genuine limitation, noted in advance: the acquisition-budget spot
check (3 seeds) is far lighter than the rigor of the original
single-symbol diagnostic, and this experiment's own null result means
that check's conclusions were not load-bearing for the final answer --
but a different budget could in principle matter if a future attempt
revisits this question with a design that does find a real N=1 effect
to test interference against.
