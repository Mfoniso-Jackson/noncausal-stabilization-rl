# Symbolic Stabilization: A Properly-Powered Test of Proportional Interference Under Uncertainty (S20), Pre-Registration

Written and committed before any results from this experiment exist.
Direct continuation of `docs/symbolic_stabilization_report.md` Future
Research item 5. Section 7.9 (`docs/symbolic_stabilization_uncertainty_interference_interaction.md`)
found that outcome uncertainty significantly shrinks the *absolute*
interference magnitude (a pre-registered, decisive, Holm-surviving
difference-in-differences result), but an exploratory, **not
pre-registered**, after-the-fact check of the *proportional* reading
(retention ratio: 45.6% at noise=0.0 vs. 50.9% at noise=0.6, at 15
seeds) suggested the absolute result might be substantially explained
by noise's already-known effect on the N=1 baseline alone, with the
proportional cost of interference closer to constant across noise
levels. That check was explicitly flagged as exploratory and
underpowered; this experiment is the properly-powered, pre-registered
direct test it called for.

## Why a self-contained, fresh 4-cell design rather than reusing Section 7.9's cells

Section 7.9 reused three already-committed cells and ran only the
fourth fresh. Three of those four numbers (most importantly, `linear_raw`'s
N=1, noise=0.0 magnitude, 0.1099) are load-bearing calibration targets
used throughout this entire report (e.g. every optimizer-calibration
experiment in Sections 7.16-7.18, 7.20 targets this exact value).
Topping up those cells with more seeds to increase power would silently
change a constant this report cites and calibrates against in a dozen
other places -- an unacceptable side effect for a single follow-up
experiment. Instead, this experiment runs **all four cells fresh**. The
N=1/noise=0.0 and N=2/noise=0.0 cells computed here are expected to
closely resemble, but are not required to exactly match, the originally
committed 0.1099/0.0501 -- a difference would reflect ordinary sampling
variation across an independent, non-overlapping seed range, not a
discrepancy requiring explanation, and does not affect any other
section of this report.

## What this tests

Hypothesis S20: outcome uncertainty modulates the magnitude of the
interference effect in **proportional** (retention-ratio) terms, not
only in absolute terms -- the direct question Section 7.9's exploratory
check could not settle with adequate power.

## Design

- Environment: `MultiSymbolCueValidityEnv(cue_validities=[0.95, 0.95], reward_noise, cue_phase=target_phase=4)`,
  `reward_noise ∈ {0.0, 0.6}` (identical levels to Section 7.9 and the
  companion report's own uncertainty sweep), `N ∈ {1, 2}` (via
  `cue_validities=[0.95]` for N=1).
- Agent: the same `MultiSymbolLinearAgentWrapper` and hyperparameters as
  every condition in this line, unchanged.
- **40 seeds per cell** (not this report's usual 15), chosen to give the
  bootstrap-based proportional test meaningfully more power than Section
  7.9's exploratory 15-seed check, while keeping runtime modest (4 cells
  x 40 seeds x 2 arms, each run a few seconds).
- Two arms per cell: `decorrelate_0` and `naive_0`, identical
  construction to every condition in this line.

## Metrics

`proxy_dependence` for symbol 0, via the same exact-probe method used
throughout this line. The retention ratio for a given noise level is
`mean(decorrelate_0, N=2) / mean(decorrelate_0, N=1)`.

## Success / failure criteria (fixed before data collection)

**Primary family (2 tests, Holm-Bonferroni corrected together):**

1. **Absolute DiD replication**: the same difference-in-differences
   formula as Section 7.9 -- `(N1@noise0 - N2@noise0)` vs. `(N1@noise0.6
   - N2@noise0.6)` -- computed fresh on this experiment's own four
   cells, at higher power. Expected to replicate Section 7.9's
   significant result if that finding is real and not specific to the
   original 15 seeds.
2. **S20_proportional_bootstrap (the key test)**: nonparametric
   bootstrap test (10,000 resamples, each of the four decorrelate-arm
   seed sets resampled independently with replacement) on the
   difference between retention ratios, `ratio(noise=0.6) -
   ratio(noise=0.0)`. Significant if the 95% percentile CI excludes
   zero. No direction is predicted in advance.

**Secondary (uncorrected manipulation checks, 4 tests):** own-effect
(`decorrelate_0` vs. `naive_0`) at each of the four cells, confirming
persistence is measurable everywhere before the ratio built from it is
interpreted.

## Reading the possible outcomes (fixed before data collection)

- **Test 1 replicates, test 2 significant**: uncertainty modulates
  interference genuinely in both absolute and proportional terms --
  resolves Section 7.9's ambiguity in favor of a real, separate effect
  on the interference mechanism itself, beyond noise's already-known
  effect on the N=1 baseline.
- **Test 1 replicates, test 2 not significant**: confirms Section 7.9's
  own exploratory suggestion with real power -- the proportional cost of
  interference is statistically indistinguishable across noise levels;
  the large absolute effect is adequately explained by noise's
  already-established effect on the N=1 baseline alone, not a separate
  effect on the interference mechanism.
- **Test 1 does not replicate**: would require diagnosis before
  interpreting test 2 at all, since Section 7.9's original absolute
  result was highly decisive (z=-26.85) and an unexpected failure to
  replicate at higher power would itself need explaining.

## What would change this plan after the fact

Nothing above will change after results are inspected, following the
same discipline as every prior pre-registration in this project.

## Result

**Both pre-registered tests reach a fully-powered, Holm-Bonferroni-surviving verdict. S20 is supported: with real statistical power, uncertainty modulates interference in proportional terms too, resolving Section 7.9's ambiguity.**

| noise | N1 | N2 | retention ratio |
|---:|---:|---:|---:|
| 0.0 | 0.1104 | 0.0498 | 45.1% |
| 0.6 | 0.0393 | 0.0195 | 49.8% |

- **Absolute DiD replication**: replicates Section 7.9's original
  finding, now even more decisively at higher power (z=-43.69, holm
  p<0.0001, vs. the original z=-26.85 at 15 seeds). The fresh N=1/N=2,
  noise=0.0 cells (0.1104, 0.0498) closely match the originally
  committed values (0.1099, 0.0501), as expected from independent
  sampling of the same underlying process.
- **S20_proportional_bootstrap (the key test)**: the retention ratio
  itself differs significantly by noise level -- the 95% bootstrap CI
  for the difference (`ratio@noise0.6 - ratio@noise0.0`) is `[0.0211,
  0.0721]`, excluding zero. The point estimate (49.8% vs. 45.1%) means
  **uncertainty modestly increases the retention ratio** -- i.e.
  *less* proportional interference, not more, under high outcome
  uncertainty.
- All four manipulation checks are clean and strongly significant
  (d=22.8, 12.2, 19.4, 7.4) -- persistence is clearly measurable in
  every cell before any ratio built from it is interpreted.

**Reading**: this resolves the ambiguity Section 7.9 left open, in
favor of a real, separate, if modest, effect of uncertainty on the
interference mechanism itself -- not merely an artifact of noise's
already-known effect on the N=1 baseline. The direction is the
opposite of what a naive "more uncertainty means more competition for
an already-degraded representation" account would predict: proportional
interference is slightly *weaker*, not stronger, when outcomes are
noisier. This is also the opposite direction from Section 7.22's
finding that a less-valid target (a different way of weakening the
underlying signal) retains *less* of its persistence under competition,
not more. The two results are not instances of one simple rule ("a
weaker signal always interferes more, or always interferes less") --
uncertainty and target validity change the interference mechanism in
different, in this case opposite, directions, and no single-variable
account offered so far in this report explains both.
