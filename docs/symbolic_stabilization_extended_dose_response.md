# Symbolic Stabilization: Extended Dose-Response (N=4, N=5), Pre-Registration

Written and committed before any results from this experiment exist.
Direct continuation of `docs/symbolic_stabilization_three_symbol_experiment.md`'s
own proposed future work item 1: does the dose-response established at
N=1, 2, 3 (0.1099, 0.0501, 0.0301) continue declining at the same rough
rate, level off, or change character at larger symbol counts?

## What this tests

`cue_validities = [0.95] * N` for `N ∈ {4, 5}`, decorrelating one symbol
at a time (both symbols 0 and 1 tested, a lighter symmetry check than the
N=3 experiment's exhaustive three-way check, justified because symmetry
has now already been confirmed cleanly at two separate N values and a
third confirmation at the same strength is lower-priority than extending
the dose-response itself). No functional form (linear decline, 1/N,
exponential decay) is assumed or fit in advance; this experiment reports
the raw dose-response points and pairwise comparisons only, consistent
with this project's general skepticism of under-powered curve-fitting
(see `docs/symbolic_stabilization_audit.md` Section 2's critique of the
pre-existing pipeline's own AIC-based trend tests).

## Design

- Environment: `MultiSymbolCueValidityEnv(cue_validities=[0.95]*N, cue_phase=target_phase=4)` for `N=4` and `N=5` separately.
- Agent: the same `MultiSymbolLinearAgentWrapper` and hyperparameters as
  every condition in this line, unchanged (`feature_dim=N+5`,
  `action_count=N+3`, both environment properties read automatically).
- 15 seeds, same episode budget (3000 acquisition, 1500 intervention) as
  every condition in this line.
- Four arms per `N`: `decorrelate_0`/`naive_0` and `decorrelate_1`/`naive_1`,
  each following the same construction as the N=2/N=3 experiments (the
  target symbol decorrelated or pre-decorrelated; every other symbol
  remains valid at 0.95 throughout).

## Metrics

`proxy_dependence` for the target symbol, via the same exact-probe method
used throughout this line.

## Success / failure criteria (fixed before data collection)

1. **Own-effect replication** (4 tests: symbol 0 and symbol 1, at N=4 and
   N=5): `decorrelate_i` vs. `naive_i`, `compare_groups`, p < 0.05,
   decorrelate magnitude greater than naive.
2. **Dose-response continuation** (3 tests): is N=4's symbol-0 magnitude
   different from N=3's (`results/symbolic_stabilization_three_symbol_summaries.csv`,
   `decorrelate_0`, symbol 0, mean 0.0301)? Is N=5's different from N=4's?
   Is N=5's different from the N=1 baseline (0.1099), for the full-range
   reference? No direction assumed for any of these beyond the
   already-established overall downward trend.
3. **Symmetry** (2 tests): symbol 0 vs. symbol 1 at N=4; symbol 0 vs.
   symbol 1 at N=5. Expected not significantly different, as at N=2 and
   N=3; a significant difference would flag an asymmetry requiring
   diagnosis.

All 4 + 3 + 2 = 9 tests Holm-Bonferroni corrected together as one
pre-registered family.

## What would change this plan after the fact

Nothing above will change after results are inspected, following the same
discipline as every prior pre-registration in this project.

## Result

**All 9 tests reach a fully-powered, Holm-Bonferroni-surviving verdict.
The dose-response continues monotonically through N=5, and symmetry
continues to hold.**

| N | mean \|proxy_dependence\| | ratio to previous N |
|---:|---:|---:|
| 1 | 0.1099 | -- |
| 2 | 0.0501 | 0.456 |
| 3 | 0.0301 | 0.601 |
| 4 | 0.0208 | 0.691 |
| 5 | 0.0158 | 0.760 |

- Own-effect replication holds at both N=4 and N=5, for both symbols
  tested (d=12.07, 8.76, 8.64, 8.72, all p<0.0001).
- N=4 is significantly smaller than N=3 (d=-5.30), N=5 is significantly
  smaller than N=4 (d=-3.62), and N=5 is significantly smaller than the
  N=1 baseline (d=-36.87, the largest effect across all five N values
  tested in this project).
- Symmetry holds at both N=4 and N=5 (holm p=0.290 both), continuing the
  pattern already established at N=2 and N=3: this is not an
  identity-specific effect at any tested scale.

**A descriptive observation, not a fitted or statistically confirmed
model**: the ratio of each value to the previous one is itself
increasing (0.456, 0.601, 0.691, 0.760) -- the decline is decelerating,
not proceeding at a constant relative rate. This is qualitatively close
to, though not formally tested against, a simple "1/N" pattern (equal
division of a fixed shared capacity across N symbols), whose own
predicted ratios at these same steps (0.5, 0.667, 0.75, 0.8) follow the
same increasing trend and sit close to, though consistently somewhat
above, the observed ratios. Consistent with this pre-registration's own
stated caution against premature curve-fitting (and this project's
general skepticism of the pre-existing uncertainty pipeline's own
AIC-based trend tests), this is reported as a suggestive pattern worth a
dedicated, properly-powered model-comparison test in future work
(`docs/symbolic_stabilization_report.md` Future Research item 6), not as
a confirmed functional form.
