# Extending the Shared-Capacity Model: Role-Asymmetric Salience and an Uncertainty Mechanism, Testing S25

Written and committed before any new data is collected or any fit of
the extended model is run.

## Why

Section 7.24 (`docs/symbolic_stabilization_mechanistic_model.md`)
found the original shared-capacity model fits the data it was built
from well, but fails both of its genuinely held-out predictions, for
two specific, named reasons:

1. **Role asymmetry.** The model treats a symbol's salience `alpha(p)
   = p^gamma` identically regardless of whether `p` is the *target's
   own* validity or a *competitor's*. The held-out target-validity
   test (S19, one point: target=0.5, companion=0.95) found the target
   retains almost exactly double what the role-symmetric model
   predicts (observed 0.0214 vs. predicted 0.0107) -- a target is more
   "protected" by its own validity than a competitor's validity
   discounts it.
2. **Uncertainty.** The model has no mechanism connecting reward-noise
   to either parameter, so its zero-order prediction (noise leaves the
   retention ratio unchanged) is falsified by S20's decisive result:
   the ratio is *higher*, not the same, under greater outcome
   uncertainty (45.11% at noise=0.0 vs. 49.75% at noise=0.6, 40 seeds,
   bootstrap CI `[0.0211, 0.0721]`, excludes zero).

This experiment adds one minimal, falsifiable parameter for each gap,
fits each from the data that already motivates it, and tests each
extension against a genuinely new held-out point -- not data already
used to fit the original model or its extension.

## The extended model

**Role asymmetry.** Add a single weight `w` (free parameter, `w > 0`)
discounting how much a *competitor's* salience counts against the
target, relative to the target's own:

```
D(N, p_t, {p_j}) = s^(N-1) * alpha(p_t) / (alpha(p_t) + w * sum_j alpha(p_j))
```

`w = 1` recovers the original model exactly. `w < 1` means competitors
count for less than the role-symmetric model assumed (protecting the
target, the direction S19's failure pointed at); `w > 1` would mean
the opposite. Critically, `w` is **not** fit from the target-validity
axis (that stays held out) -- it is fit, jointly with `s`, from the
**same symmetric N=1..7 dose-response data already used to fit `s`
alone** in the original model. In the symmetric case (every symbol at
the same validity, each symbol's own retention measured as "the
target" of its own probe by construction), this formula reduces to
`D(N) = s^(N-1) / (1 + w*(N-1))` -- the original model's `D(N) =
s^(N-1)/N` is the special case `w=1`. Two parameters from the same
data that previously fit one is a strictly more flexible fit to the
same N=1..7 curve, so it is reported honestly as such (not treated as
a free improvement); the real test of `w` is the held-out prediction
below, not fit quality on this set.

**Uncertainty.** Add a second, independent multiplicative term on the
retention ratio itself, capturing the *empirically observed direction*
(higher noise, higher retention) rather than a naively-assumed one:

```
D_noise(N, p_t, {p_j}, noise) = D(N, p_t, {p_j}) * (1 + eta * noise)
```

`eta` (free parameter) is fit from the N=2, target=companion=0.95
retention ratios already established at noise in {0.0, 0.6}
(`docs/symbolic_stabilization_proportional_interference_uncertainty.md`,
S20). `eta = 0` recovers the original model's (falsified) invariance
prediction exactly.

## New data required

**One new noise level, N=1 and N=2, reusing S20's own machinery
unchanged** (`experiments/symbolic_stabilization_proportional_interference_uncertainty_experiment.py`'s
`run_decorrelate_arm(num_symbols, reward_noise, seed)` /
`run_naive_arm(num_symbols, reward_noise, seed)`, both already generic
over `num_symbols` and `reward_noise`): `reward_noise=0.3` (the
midpoint between the two already-tested levels, and already an
established level in the companion report's own single-agent
uncertainty sweep, `results/cue_validity_uncertainty_sweep_summaries.csv`,
though that N=1-only data is not reused directly here since this
experiment needs its own N=1/N=2 pair collected under the identical
multi-symbol protocol). `target=companion=0.95`, `num_symbols in {1,
2}`, 40 seeds each (matching S20's own power, not the original 15),
`decorrelate_0`/`naive_0` arms.

## Fitting procedure (fixed before any fit is run)

A. Jointly fit `(s, w)` via `scipy.optimize.curve_fit` on the same raw
   per-seed symmetric N=1..7 data used in the original model
   (`V(N) = V1_095 * s^(N-1) / (1 + w*(N-1))`).
B. Fit `gamma` on the companion-validity axis (N=2, target fixed at
   0.95, companion in {0.0, 0.5, 0.95}), with `(s, w)` fixed from (A) --
   the same axis and procedure as the original model, just with `w`
   now a fixed input rather than implicitly 1.
C. Fit `eta` on the N=2 noise axis (noise in {0.0, 0.6}, target=
   companion=0.95), with `(s, w, gamma)` fixed from (A)-(B).
D. Generate point predictions, with all four parameters fixed and zero
   further fitting:
   - **Target-validity held-out set**: `p_t` in {0.5, 0.65, 0.8},
     companion fixed at 0.95 (`docs/symbolic_stabilization_target_validity_architecture.md`,
     `docs/symbolic_stabilization_target_validity_sweep.md`). `p_t=0.95`
     is excluded from this test -- it is numerically the same
     symmetric-N=2 configuration already used to fit `(s, w)` in step
     A, not an independent data point.
   - **Noise held-out point**: `reward_noise=0.3`, N=1 and N=2,
     target=companion=0.95 -- the new data collected above, not used
     in fitting `eta`.

## Success / failure criteria (fixed before data collection)

**Role-asymmetry extension**: tested against the 3-point target-
validity held-out set, each scored at the same 25% relative-error
tolerance the original model used for its single S19 point (on the
predicted vs. observed absolute magnitude, not the ratio).
**Supported** if all three points are within tolerance;
**partially supported** if one or two are; **not supported** if none
are. This is a strictly harder bar than the original single-point
test (three independent chances to fail, not one), by design.

**Uncertainty extension**: tested against the single new
`reward_noise=0.3` held-out point, scored on the predicted vs. observed
retention ratio (not absolute magnitude, matching how the original
noise effect was itself established) at the same 25% relative-error
tolerance. **Supported** if within tolerance; **not supported**
otherwise.

**Model comparison (descriptive only, not a pass/fail test)**: AIC/BIC
of the 2-parameter `(s, w)` dose-response fit against the original
1-parameter `s`-only fit, on the same pooled N=1..7 data -- reported
honestly; a 2-parameter fit improving RSS on data it has more freedom
to fit is expected and not informative on its own, which is exactly
why `w`'s real test is the held-out set, not this comparison.

Null or non-surviving results for either extension are valid,
reportable outcomes -- including the original model's two failures
turning out not to be fixable by these specific, minimal extensions.

## What would change this plan after the fact

Nothing above will change after results are inspected, following the
same discipline as every prior pre-registration in this project.
