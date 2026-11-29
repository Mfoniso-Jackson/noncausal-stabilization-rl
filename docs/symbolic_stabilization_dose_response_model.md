# Exploratory Model Comparison: Symbol-Count Dose-Response

**This is exploratory, post-hoc analysis on already-collected data, not a
pre-registered experiment.** No new agent training was run to produce
this; it fits candidate models to the 75 raw per-seed observations (15
seeds x N=1..5) already committed in `docs/symbolic_stabilization_three_symbol_experiment.md`
and `docs/symbolic_stabilization_extended_dose_response.md`, via
`analysis/fit_dose_response_model.py`. Both of those documents flagged
the dose-response's decelerating decline as "a descriptive observation,
not a fitted or statistically confirmed model"; this analysis resolves
that explicitly, fitting all 75 raw observations rather than the 5 per-N
means, specifically to avoid the kind of under-powered, mean-only
curve-fitting `docs/symbolic_stabilization_audit.md` Section 2 critiqued
in the pre-existing, unrelated uncertainty pipeline.

## Candidate models

Four simple, two-parameter functional forms, fit by nonlinear least
squares (`scipy.optimize.curve_fit`) directly to all 75 `(N, |proxy_dependence|)`
pairs:

- **Power law**, `y = a * N^b`. Includes pure "1/N" (equal division of a
  fixed shared capacity across N symbols) as the special case `b = -1`.
- **Hyperbolic with offset**, `y = a / (N + c)`.
- **Exponential decay**, `y = a * exp(b*N)`.
- **Linear**, `y = a + b*N` (included as a naive baseline, given the
  already-visible deceleration makes a poor fit expected here).

## Result

| model | fitted parameters | R² | AIC | BIC |
|---|---|---:|---:|---:|
| **Power law** | a=0.1102±0.0006, b=−1.178±0.010 | **0.996** | **−914.6** | **−910.0** |
| Hyperbolic offset | a=0.0842±0.0014, c=−0.236±0.014 | 0.994 | −891.6 | −886.9 |
| Exponential | a=0.1996±0.0049, b=−0.623±0.016 | 0.975 | −777.2 | −772.6 |
| Linear | a=0.1106±0.0042, b=−0.0217±0.0013 | 0.799 | −621.9 | −617.3 |

**The power-law model decisively dominates** (AIC lower by 23+ against
every alternative; a difference this large is unambiguous, not a close
call). The fitted exponent, `b = −1.178 ± 0.010`, is close to, but
statistically distinguishable from, the pure "1/N" prediction (`b=-1`)
of an equal-division-of-shared-capacity account: the 95% confidence
interval (`b ∈ [−1.198, −1.157]`, roughly ±2 SE) does not contain −1.
Persistence declines somewhat *faster* than strict inverse proportionality
to symbol count would predict, though the same qualitative family (a
power-law decay, not an exponential or linear one) fits far better than
either alternative.

## Reading

This is the first quantitative (not just qualitative) characterization
of the symbol-count dose-response in this research line. It upgrades
the earlier "suggestive, 1/N-like" descriptive observation to an actual
fitted, decisively-preferred functional form, while being honest that
the best-fit exponent is not exactly the simplest theoretical prediction.
A exponent steeper than −1 is consistent with, among other
possibilities, capacity being shared somewhat *super-additively* across
symbols (each additional symbol costs disproportionately more shared
capacity than the last, rather than an equal fixed share), though this
analysis does not test any specific mechanistic account of why the
exponent takes this particular value — it only establishes, with real
statistical power, which simple functional form the data actually
favor.

## Limitations

- **Interpolation, not extrapolation.** This fit describes `N=1` through
  `N=5` only. Using it to predict behavior at substantially larger `N`
  (ten, a hundred) is not justified by this analysis; the fitted
  exponent could itself change outside the tested range (e.g. if
  persistence approaches a nonzero floor rather than continuing toward
  zero, which a pure power law cannot express).
- **Four candidates, not an exhaustive search.** Other functional forms
  (e.g. a power law with a floor, `y = a*N^b + d`; a stretched
  exponential) were not tested. The claim is that power law is the best
  of these four specific, simple candidates, not that it is the uniquely
  correct description of the underlying process.
- **One agent class, one validity level.** As with every experiment in
  this research line to date, this fit describes `linear_raw`-equivalent
  agents with every genuinely-valid symbol at validity 0.95 specifically.
- **Descriptive, not mechanistic.** A well-fitting power law is a
  description of the dose-response's shape; it is not, by itself,
  evidence for any specific capacity-sharing mechanism (equal division,
  super-additive cost, or otherwise). `docs/symbolic_stabilization_report.md`
  Future Research item 6 (a Rescorla-Wagner-style or attention-allocation
  model fit directly to this data) remains the natural next step toward
  an actual mechanistic account.
