# Symbolic Stabilization: Dose-Response Extension (N=6, N=7), Pre-Registration

Written and committed before any results from this experiment exist.
Direct continuation of `docs/symbolic_stabilization_report.md` Future
Research item 1: does the power-law dose-response fit decisively
preferred in `docs/symbolic_stabilization_dose_response_model.md`
(`y = a * N^b`, `a=0.1102±0.0006`, `b=-1.178±0.010`, fit to N=1..5 raw
data) continue to hold at larger symbol counts, or does persistence
instead approach a nonzero floor -- a possibility that fit's own
Limitations section flagged as untestable by interpolation alone.

## What this tests

`cue_validities = [0.95] * N` for `N ∈ {6, 7}`, decorrelating one symbol
at a time (symbols 0 and 1 both tested, matching the symmetry-check
weight used at N=4 and N=5 in `docs/symbolic_stabilization_extended_dose_response.md`).
Hypothesis S16: the power-law fit (refit using all raw observations
through N=7) continues to dominate a power-law-with-floor alternative,
and the observed N=6/N=7 means fall close to the N=1..5 fit's point
predictions, rather than plateauing above them.

## Design

- Environment: `MultiSymbolCueValidityEnv(cue_validities=[0.95]*N, cue_phase=target_phase=4)` for `N=6` and `N=7` separately.
- Agent: the same `MultiSymbolLinearAgentWrapper` and hyperparameters as
  every condition in this line, unchanged (`feature_dim=N+5`,
  `action_count=N+3`, both read automatically from the environment).
- 15 seeds, same episode budget (3000 acquisition, 1500 intervention) as
  every condition in this line.
- Four arms per `N`: `decorrelate_0`/`naive_0` and `decorrelate_1`/`naive_1`,
  identical construction to every prior N in this line.

## Metrics

`proxy_dependence` for the target symbol, via the same exact-probe method
used throughout this line.

## Success / failure criteria (fixed before data collection)

**Confirmatory family (9 tests, Holm-Bonferroni corrected together, same
structure as the N=4/N=5 extension):**

1. **Own-effect replication** (4 tests: symbol 0 and symbol 1, at N=6 and
   N=7): `decorrelate_i` vs. `naive_i`, `compare_groups`, p < 0.05,
   decorrelate magnitude greater than naive.
2. **Dose-response continuation** (3 tests): is N=6's symbol-0 magnitude
   different from N=5's (`results/symbolic_stabilization_extended_dose_response_summaries.csv`,
   `decorrelate_0`, mean 0.0158)? Is N=7's different from N=6's? Is N=7's
   different from the N=1 baseline (0.1099)? No direction assumed beyond
   the already-established downward trend.
3. **Symmetry** (2 tests): symbol 0 vs. symbol 1 at N=6; symbol 0 vs.
   symbol 1 at N=7. Expected not significantly different, as at every
   prior N in this line.

**Secondary, exploratory analysis (not part of the hypothesis family,
reported descriptively per this project's standing skepticism of
under-powered curve-fitting, following the same discipline as
`docs/symbolic_stabilization_dose_response_model.md` itself):**

4. Refit the power law (`y = a*N^b`) to all raw per-seed observations
   from N=1 through N=7 (now 105 points: 15 seeds x 7 N values, symbol 0
   only, matching the original fit's scope) and compare against a
   power-law-with-floor model (`y = a*N^b + d`) by AIC. If the floor
   model's AIC is lower by the same decisive margin (>10) the original
   model-comparison analysis used to prefer power law over its own
   alternatives, that is read as evidence the dose-response is
   approaching a nonzero floor rather than continuing toward zero. If
   the plain power law remains preferred or the floor model's fitted `d`
   is not meaningfully different from zero, that is read as the fit
   continuing to hold at this extended range.

## What would change this plan after the fact

Nothing above will change after results are inspected, following the
same discipline as every prior pre-registration in this project.

## Result

**All 9 confirmatory tests reach a fully-powered, Holm-Bonferroni-surviving
verdict, continuing every pattern established through N=5. The secondary
exploratory model comparison requires an honest caveat beyond what this
pre-registration anticipated.**

| N | mean \|proxy_dependence\| |
|---:|---:|
| 1 | 0.1099 |
| 5 | 0.0158 |
| 6 | 0.0119 |
| 7 | 0.0091 |

- Own-effect replication holds at both N=6 and N=7, both symbols (d=9.86,
  6.79, 5.91, 6.36, all p<0.0001).
- N=6 is significantly smaller than N=5 (d=-3.40), N=7 is significantly
  smaller than N=6 (d=-3.50), and N=7 is significantly smaller than the
  N=1 baseline (d=-41.84).
- Symmetry continues to hold at both N=6 and N=7 (holm p=1.0 both).

**Secondary exploratory model comparison** (refit on all 105 raw
observations, N=1 through N=7, symbol 0 only): the power-law-with-floor
model's AIC is lower by 29.0 -- comfortably past the >10 decisive margin
this pre-registration specified for reading the dose-response as
approaching a nonzero floor. But the fitted floor itself is **negative**
(`d = -0.0054 ± 0.0010`), not positive: extrapolating both fitted curves
out to N=20, 50, 100 shows the floor model's prediction crossing zero and
going negative, which is physically impossible for a magnitude metric
that cannot be negative. This is not the "approaching a positive floor"
pattern criterion 4 was written to detect; it is instead a better local
fit, through N=7, purchased by an extra free parameter with an
extrapolation that is uninterpretable past the tested range. **Read
honestly: the N=6/N=7 data do not support a nonzero-floor interpretation
of the dose-response.** The plain power law remains the physically
sensible description, though its own fitted exponent has shifted
slightly with the two new points (`b=-1.196` refit on N=1..7, vs.
`b=-1.178` on N=1..5 alone) -- a small, continuing illustration of this
pre-registration's own point that the N=1..5 fit was interpolation, not
extrapolation, and the exponent is not perfectly stable as the tested
range grows. Both exponents remain far steeper than linear and firmly in
the same power-law family; nothing here overturns the N=1..5 report's
qualitative conclusion.
