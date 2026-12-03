# Symbolic Stabilization: A Formal Shared-Capacity (Rescorla-Wagner-Style) Model, Pre-Registration

Written and committed before this analysis's fits or predictions are
computed. Direct continuation of `docs/symbolic_stabilization_report.md`
Future Research item 7. Section 3/12 of that report draws a qualitative
parallel between this project's multi-symbol interference dose-response
and classical cue-competition phenomena (blocking, overshadowing),
explicitly flagged in the Limitations section as "offered at the level of
qualitative prediction, not mechanism." This analysis is the quantitative
test that parallel invited: a specific, named, parameter-light mechanistic
model, fit to a subset of this report's already-collected data, then used
to generate genuinely out-of-sample predictions for two other already-
collected results it was not fit to, scored against fixed-in-advance
criteria.

This is a re-analysis of already-collected data, not a new RL experiment
-- no new training runs are required; every cell this analysis uses is
already committed to `results/`. The "pre-registration" discipline here
means the model form, the train/test split, and the scoring criteria are
fixed below, in writing, before any fit is run or any prediction is
compared to its target.

## The model

Let `p` denote a symbol's own `cue_validity` parameter (0 to 1, this
environment's own informativeness scale -- `cue_validity=0` is chance,
`cue_validity=1` is the most informative level this environment can
express). Define a **salience function** `alpha(p) = p^gamma` (`gamma >=
0` a free parameter, `alpha(0) = 0`: a wholly uninformative symbol
competes for no shared capacity). Define a **shape discount** `s in
(0, 1]`, a single constant multiplicative cost per additional symbol
*slot* present, regardless of that slot's own validity (capturing the
already-established, non-competitive action-space cost quantified by the
padded-shape controls, Sections 7.3/7.5).

For a target symbol with its own validity `p_t`, concurrently present
with `N-1` other symbols of validities `{p_j}`, the model's prediction for
the **retention ratio** -- the post-intervention residual-dependence
magnitude at this N, divided by that same symbol's own single-symbol
(N=1) magnitude `V_1(p_t)` -- is:

```
D(N, p_t, {p_j}) = s^(N-1) * alpha(p_t) / (alpha(p_t) + sum_j alpha(p_j))
```

This is the Rescorla-Wagner multiple-cue asymptotic-share prediction
(each concurrently-valid cue's share of a fixed, shared capacity is
proportional to its own salience, here allowed to be a nonlinear,
`gamma`-parameterized function of validity rather than validity itself)
multiplied by the already-established, independently-motivated shape
cost. At `N=1` (no competitors), `D=1` by construction, matching every
own-effect manipulation check already run in this report.

The predicted absolute magnitude is `V_pred = D(N, p_t, {p_j}) * V_1(p_t)`,
where `V_1(p_t)` is taken directly from already-committed, independent
single-symbol data (the companion report's own validity sweep,
`results/cue_validity_proxy_dependence_summaries.csv`), never fit here.

**What this model does not claim.** As Section 3/12 already states, no
claim is made that the same trial-level associative-strength update
equation is literally computed inside this project's Q-learning agents.
The claim under test is narrower and falsifiable: that the *shape* of
competition for persistent influence across concurrently-valid symbols
is well-described by a shared, validity-weighted capacity split of this
specific functional form.

## Data split

**Fitting set (2 free parameters, fit on raw per-seed observations, not
means, matching the convention of `analysis/fit_dose_response_model.py`):**

1. `s` is fit from the **symmetric N=1..7 dose-response** (all symbols at
   validity 0.95: `symbolic_stabilization_identity_summaries.csv`,
   `..._three_symbol_summaries.csv`, `..._extended_dose_response_summaries.csv`,
   `..._dose_response_n6_n7_summaries.csv`). Because every symbol has
   identical validity at every N here, `alpha` cancels exactly regardless
   of `gamma`, so this data pins `s` alone: `D(N) = s^(N-1) / N`. `V_1(0.95)
   = 0.10989` (companion report, `v0.95_decorrelate`, already established,
   contributes no free parameter).
2. `gamma` is fit from the **companion-validity axis at N=2** (target
   fixed at 0.95, companion validity in {0.0, 0.5, 0.95}:
   `symbolic_stabilization_padded_control_summaries.csv` (companion=0.0),
   `symbolic_stabilization_asymmetric_validity_summaries.csv`
   (companion=0.5), `symbolic_stabilization_identity_summaries.csv`
   (companion=0.95)), with `s` fixed from step 1.

**Held-out test set (used only after both parameters are fixed, zero
further fitting):**

3. **S19 transfer (target-validity axis)**: `symbolic_stabilization_target_validity_summaries.csv`,
   N=2, target validity 0.5, companion validity 0.95. This swaps *which*
   symbol's validity is reduced relative to the fitting set's
   companion-validity axis (there, the *companion's* validity varied with
   the target fixed at 0.95; here, the *target's* own validity varies with
   the companion fixed at 0.95) -- a genuine test of whether `alpha(p)`
   operates the same way regardless of a symbol's role, not a re-fit of
   the same axis. `V_1(0.5) = 0.06193` (companion report, already
   established, contributes no free parameter).
4. **S9/S20 invariance (uncertainty axis)**: the model has no mechanism
   connecting reward-delivery noise to either `s` or `alpha` -- noise
   governs reward stochasticity, not any symbol's own validity or the
   action space's shape. Its zero-order prediction is therefore that the
   retention ratio `D` is **unchanged** by reward noise, since a noise
   level that discounted every symbol's salience equally would cancel out
   of the ratio entirely. This prediction is scored directly against
   Section 7.23's already-decisive, pre-registered verdict (S20): the
   95% bootstrap CI on `D(noise=0.6) - D(noise=0.0)` is `[0.0211, 0.0721]`,
   already established to exclude zero.

## Analysis plan

A. Fit `s` via `scipy.optimize.curve_fit` on all raw per-seed N=1..7
   magnitudes (`V(N) = V_1(0.95) * s^(N-1) / N`, `V_1(0.95)` fixed, `s`
   the only free parameter).
B. Fit `gamma` via `scipy.optimize.curve_fit` on the 3-cell,
   45-observation companion-validity-axis raw data, `s` fixed from (A).
C. **Descriptive model comparison (exploratory, not a hypothesis test,
   framed the same way as `analysis/fit_dose_response_model.py`)**: AIC/BIC
   of this model (1 free parameter on the N=1..7 curve, since `gamma`
   plays no role there) against the already-fit two-parameter power law
   (Sections 7.7/7.19, `a * N^b`), on the same pooled N=1..7 raw data.
   Lower AIC wins, accounting for parsimony; reported honestly either way.
D. Generate point predictions for the two held-out cells (S19, S9/S20)
   using the parameters fixed in (A)-(B), with no further fitting.

## Success / failure criteria (fixed before any fit is run)

**Held-out prediction 1 (S19 transfer)**: fixed tolerance of 25% relative
error. **Supported** if `|V_pred - V_observed| / V_observed <= 0.25`;
**not supported** otherwise. (25% is a plain, pre-declared, round number,
not tuned to any result -- a genuinely falsifiable test, not a test
calibrated to pass.)

**Held-out prediction 2 (S9/S20 invariance)**: **supported** only if
Section 7.23's bootstrap CI on the retention-ratio difference includes
zero (no detectable noise-dependence of the ratio, consistent with the
model's structural silence on noise); **rejected** if that CI excludes
zero, since the model then demonstrably fails to predict a real,
already-decisively-established effect.

**Model comparison (C)**: reported descriptively regardless of outcome,
explicitly not treated as a pass/fail test of the model's validity --
a named mechanistic model with fewer free parameters that is merely
*competitive with* (not necessarily better than) a purely descriptive fit
is still informative, and a worse AIC does not by itself falsify the
model, since the two held-out predictions (not this comparison) are this
analysis's actual confirmatory tests.

## Reading the possible outcomes (fixed before data collection)

- **Both held-out predictions supported**: a real, quantitative success
  for the shared-capacity account -- strong evidence the same
  mechanism, not just description, underlies this report's entire dose-
  response/validity/uncertainty findings.
- **Prediction 1 supported, prediction 2 rejected**: the model
  generalizes correctly across the two validity axes (own vs. companion)
  but has no account of why uncertainty changes the ratio -- informative
  about what the mechanism is sensitive to and what it is silent on.
- **Prediction 1 rejected, prediction 2 supported**: an asymmetry between
  how a symbol's own validity and a competitor's validity affect
  retention, not captured by treating `alpha(p)` as role-independent --
  itself a specific, actionable finding about where the simple account
  breaks.
- **Both rejected**: the shared-capacity account, in this specific
  parametric form, is quantitatively inadequate beyond the data it was
  fit to, even though the qualitative parallel (Section 3) may still
  hold. This would be reported plainly, not reframed as a different,
  more forgiving test post-hoc.

## What would change this plan after the fact

Nothing above will change after results are inspected, following the
same discipline as every prior pre-registration in this project.

## Result

**Mixed, and genuinely informative in both directions. The model fits the data it was fit to well -- better, on a parsimony-adjusted basis, than the purely descriptive power law -- but both held-out predictions fail, for two different and specific reasons.**

| parameter | fit on | value |
|---|---|---:|
| `s` (shape discount per added slot) | symmetric N=1..7 dose-response, 105 raw observations | 0.9135 +/- 0.0030 |
| `gamma` (salience convexity) | companion-validity axis (N=2), 45 raw observations | 2.2735 +/- 0.0617 |

**Fit quality on the fitting set is strong.** The 1-parameter model (`s` alone; `gamma` plays no role when every symbol shares the same validity) reproduces the symmetric N=1..7 dose-response closely (e.g. N=3: observed 0.0301, predicted 0.0306; N=7: observed 0.0091, predicted 0.0091) and its AIC (-1325.30) is *lower* (better) than the already-established two-parameter power law re-fit on the same pooled data (-1292.89, `a=0.1104, b=-1.196`) -- a named, one-parameter mechanistic account out-performing a purely descriptive two-parameter fit, even after accounting for its extra parsimony. `gamma=2.27` (companion-validity axis) says competitive salience grows considerably faster than validity itself: a companion at validity 0.5 competes far less than half as strongly as a companion at validity 0.95, not proportionally.

**Held-out prediction 1 (S19 transfer) is NOT SUPPORTED.** Using `s` and `gamma` fixed from the fitting set, with no further fitting, the model predicts a target symbol at validity 0.5 (companion fixed at 0.95, N=2) should retain only 17.2% of its own single-symbol magnitude (`V_pred=0.0107`). The actual observed value is 0.0214 -- almost exactly double the prediction, and a 50.0% relative error against the pre-declared 25% tolerance. The model, fit entirely on an axis that varies a *competitor's* validity, systematically under-predicts how much a symbol retains when it is that symbol's *own* validity that is reduced instead: a weak target is more "protected" under competition than a role-independent salience function implies. Treating `alpha(p)` as the same function regardless of whether `p` belongs to the target or a competitor is where this simple account breaks.

**Held-out prediction 2 (S9/S20 invariance) is REJECTED.** The model has no mechanism linking reward-delivery noise to either parameter, so its zero-order prediction -- that the retention ratio itself should not depend on noise, since an equal salience discount for every symbol would cancel out of the ratio -- is falsified by Section 7.23's own already-decisive result (bootstrap CI `[0.0211, 0.0721]`, excluding zero). Whatever uncertainty is doing to interference, it is not simply discounting every symbol's salience by the same shared factor.

**Reading**: the qualitative parallel Section 3/12 draws between this report's findings and classical cue competition survives a real quantitative test, but only on the axis it was built from -- symmetric competition among equally-reliable cues, and asymmetric competition driven by a *competitor's* validity. It does not survive as a general-purpose account: it has no mechanism for outcome uncertainty at all (and is directly falsified there), and it does not transfer correctly across the target/companion role distinction that Sections 7.8 and 7.22 treat as two faces of the same validity axis. Future Research item 7 is read as **done, not resolved**: a specific, falsifiable, quantitatively-successful-on-half-the-data model now exists, and its two clean failures point at exactly what a better account would need to add -- a role-dependent (not role-symmetric) salience term, and a genuinely separate mechanism for outcome uncertainty's effect on the interference mechanism, not a shared-discount extension of this one.
