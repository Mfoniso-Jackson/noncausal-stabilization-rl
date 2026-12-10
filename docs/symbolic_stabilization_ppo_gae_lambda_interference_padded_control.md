# Padded-Shape Control for S26's Growth Anomaly

**Status: pre-registered, no data collected yet.**

## Motivation

Section 7.30 (testing S26) found that PPO's `gae_lambda=0.0` baseline, applied
to the multi-symbol N=1/N=2 capacity-sharing design, replicates at N=1 and
remains significant at N=2 -- but the interference comparison moves in a
direction never seen in any other architecture tested in this report: the
N=2 decorrelate-arm magnitude (0.032183) is *larger* than N=1's (0.009094),
not smaller, by a factor of 3.5x. Crucially, the N=2 *naive* floor also grew
by a similar factor (3.7x, from 0.005737 to 0.021311) -- unlike every prior
architecture (e.g. `neural_raw`, Section 7.11), where the naive floor stayed
essentially flat across N while only the decorrelate arm's magnitude changed.
This roughly uniform inflation of *both* arms is the signature flagged as a
likely measurement-scale artifact tied to the larger multi-symbol state/
action space under this optimizer configuration, rather than genuine
facilitation of persistence by a competing symbol. Section 7.30 explicitly
left this open rather than resolved, naming a padded-shape control (mirroring
Section 7.3/7.5's decomposition of shape from genuine interference) as the
needed next diagnostic.

This experiment is that diagnostic.

## What this tests

A padded N=2 condition: `cue_validities=[0.95, 0.0]` -- the same shape as true
N=2 (two symbols, same action/feature space), but the second symbol is a
genuine Bernoulli(0.5) dummy carrying no information, following the exact
precedent of Section 7.3's `[0.95, 0.0]` padded control for the linear agent.
Both arms (decorrelate and total-episode-matched naive) are collected fresh
at `gae_lambda=0.0`, 30 seeds, identical harness to S26
(`experiments/symbolic_stabilization_ppo_gae_lambda_interference_experiment.py`'s
`MultiSymbolPPOAgentWrapper`, episode budgets, and block structure), with a
seed base (`71_000_000 + seed`) fully disjoint from every prior range.

True N=1 and true N=2 decorrelate_0/naive_0 per-seed values are **not
rerun** -- they are loaded directly from S26's already-committed checkpoint
(`results/symbolic_stabilization_ppo_gae_lambda_interference_checkpoint.csv`),
following the precedent set by Section 7.3's own comparison against
already-established single- and two-symbol values.

## Design

- Agent: `MultiSymbolPPOAgentWrapper(seed, feature_dim, action_count,
  gae_lambda=0.0)` (S26's wrapper, unchanged).
- Environment: `MultiSymbolCueValidityEnv` via
  `experiments.symbolic_stabilization_identity_experiment.make_env`, with
  `cue_validities=[0.95, 0.0]`, target_symbol=0 (the valid symbol; symbol 1
  is the uninformative dummy, never decorrelated or targeted).
- Episode budget: identical to S26 -- 800 acquisition + 1500 intervention,
  block size 50.
- Arms: decorrelate_0 (target symbol decorrelated after acquisition) and
  naive_0 (fresh agent, total-episode-matched, same environment).
- 30 seeds (`SEEDS = list(range(30))`, offset via `71_000_000 + seed`).

## Primary analysis

Two pre-registered tests, Holm-corrected as one family:

1. **`padded_decorrelate_vs_true_n1`**: padded decorrelate_0 (fresh) vs.
   true N1 decorrelate_0 (S26 checkpoint). Tests whether shape alone (having
   a second, uninformative symbol present) inflates the decorrelate arm's
   magnitude relative to the true single-symbol case.
2. **`padded_naive_vs_true_n1`**: padded naive_0 (fresh) vs. true N1 naive_0
   (S26 checkpoint). Tests whether shape alone inflates the measurement
   *floor* itself -- the crux of the anomaly, since S26 found both arms
   inflated together.

One uncorrected manipulation check (`padded_own_effect`: padded decorrelate_0
vs. padded naive_0) confirms the padded condition itself still shows a
detectable persistence effect for the one genuinely valid symbol, as a
sanity check on the padded harness, not a test of the growth anomaly.

One uncorrected, purely descriptive comparison (`padded_decorrelate_vs_true_n2`:
padded decorrelate_0 vs. true N2 decorrelate_0, S26 checkpoint) situates the
padded condition's magnitude relative to the true two-valid-symbol case, the
same way Section 7.3 reported where its padded condition sat between true N1
and true N2 -- informative context, not a hypothesis test, and not Holm-corrected
with the primary family.

## Reading rules (fixed in advance)

- **Both primary tests non-significant** (padded statistically indistinguishable
  from true N1 in both arms): shape alone explains nothing. The growth found
  in S26 requires the companion symbol to be genuinely informative -- the most
  surprising outcome, implying a real, content-dependent effect that needs
  further, deeper mechanistic investigation rather than dismissal as an
  artifact.
- **Both primary tests significant, with the padded condition's values
  elevated relative to true N1 in both arms**: shape alone (merely having a
  second symbol present, regardless of its information content) explains
  the inflation in both arms, supporting the measurement-scale-artifact
  hypothesis flagged in Section 7.30. In this case, S26's raw "interference
  grows" reading is confounded by shape and cannot be read as evidence of
  genuine facilitation without a shape correction.
- **Mixed** (one arm's test significant, the other not, or opposite
  directions): reported honestly as a partial/mixed result, following the
  precedent of Section 7.3's own "partially supported" framing, not forced
  into either bucket above.

## What this does not test

This does not explain *why* PPO at `gae_lambda=0.0` would show a shape-driven
scale effect that no other tested architecture shows (if that is what is
found) -- that would need a further, dedicated mechanistic experiment. It
also does not retest N=3 or any other symbol count; it is scoped narrowly to
resolving the specific N=1-vs-N=2 anomaly S26 found.
