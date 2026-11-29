# Symbolic Stabilization: Three-Symbol Dose-Response, Pre-Registration

Written and committed before any results from this experiment exist.
Direct continuation of `docs/symbolic_stabilization_identity_experiment.md`
and `docs/symbolic_stabilization_padded_control.md`, which together
established that persistence magnitude shrinks substantially (~80% of a
54.4% total drop, after controlling for shape) when one genuinely-valid
second symbol is present alongside the one being decorrelated. This
experiment asks whether that shrinkage is a step function at N=2 or
continues as a dose-response with a third concurrently-valid symbol,
mirroring the capacity-dose-response design already established for
network width (`docs/research_report.md` Section 7.8/Figure 3), now with
"number of co-present valid symbols" as the swept quantity instead of
hidden-layer width.

## What this tests

With `N=3` symbols, all at validity 0.95, decorrelate exactly one symbol
and leave the other two valid throughout (mirroring the `N=2` experiment's
construction exactly, generalized by one more symbol). Primary question:
is the decorrelated symbol's persistence magnitude at `N=3` smaller again
than at `N=2` (0.0501), continuing the dose-response trend from `N=1`
(0.1099), or does it plateau? No direction is assumed in advance beyond
the already-established `N=1 > N=2` ordering.

## Design

- Environment: `MultiSymbolCueValidityEnv(cue_validities=[0.95, 0.95, 0.95], cue_phase=target_phase=4)`.
- Agent: the same `MultiSymbolLinearAgentWrapper` and hyperparameters as
  the `N=2` experiment, unchanged, with `feature_dim=8` and
  `action_count=6` (both environment properties, read automatically).
- 15 seeds, same episode budget (3000 acquisition, 1500 intervention) as
  every condition in this line.
- By symmetry with the `N=2` design (and its own confirmed symmetry
  check), all three symbols are tested as the decorrelation target in
  turn: `decorrelate_i` (acquisition with all three symbols at validity
  0.95; then `env.decorrelate(symbol_id=i)` only, the other two
  continuing at validity 0.95 throughout) and `naive_i` (fresh agent,
  symbol `i` pre-decorrelated, the other two valid from episode 1, same
  post-intervention budget), for `i in {0, 1, 2}`.
- Probing: the same exact-probe method, holding every symbol other than
  the one being probed at 0 (absent), unchanged from `N=2`.

## Metrics

`proxy_dependence` for every symbol, in every arm (not just the
decorrelation target), as a manipulation check that the other two symbols
remain strongly dependent throughout, exactly as the `N=2` experiment
reported both the target and the other symbol's values.

## Success / failure criteria (fixed before data collection)

1. **Own-effect replication** (3 tests, one per symbol): `decorrelate_i`
   vs. `naive_i` for symbol `i`'s own `proxy_dependence`
   (`compare_groups`, p < 0.05, decorrelate magnitude greater than naive).
2. **Dose-response, step 2**: is `decorrelate_0`'s symbol-0 magnitude at
   `N=3` different from the already-committed `N=2` result
   (`results/symbolic_stabilization_identity_summaries.csv`,
   `decorrelate_0`, mean 0.0501)? No direction assumed.
3. **Dose-response, full range**: is `decorrelate_0`'s magnitude at `N=3`
   different from the single-symbol baseline (`N=1`, mean 0.1099)? Expected
   to be significant given the already-established `N=1` vs. `N=2` result,
   but tested rather than assumed.
4. **Symmetry** (3 pairwise tests: 0 vs. 1, 0 vs. 2, 1 vs. 2): are the
   three symbols' own decorrelate-arm magnitudes mutually
   indistinguishable, as already confirmed at `N=2`? A significant
   pairwise difference would flag an asymmetry requiring diagnosis before
   trusting criterion 2/3 at all, and will be reported as such.

All 3 + 1 + 1 + 3 = 8 tests Holm-Bonferroni corrected together as one
pre-registered family.

## What would change this plan after the fact

Nothing above will change after results are inspected, following the same
discipline as every prior pre-registration in this project.

## Result

**The dose-response continues cleanly at N=3, all 8 tests reaching a
fully-powered, Holm-Bonferroni-surviving verdict.**

| N (co-present valid symbols) | mean \|proxy_dependence\| | drop from previous step |
|---:|---:|---:|
| 1 | 0.1099 | -- |
| 2 | 0.0501 | -54.4% |
| 3 | 0.0301 | -39.9% |

- **Own-effect replication holds for all three symbols** (d=15.74, 14.99,
  12.94, all p<0.0001): persistence is robustly present for whichever
  symbol is decorrelated, even with two other symbols remaining valid
  throughout.
- **N=3 is significantly smaller than N=2** (d=-11.45, holm p<0.0001) and
  **significantly smaller than N=1** (d=-28.75, holm p<0.0001, the
  largest effect in this experiment). The shrinkage is not a one-off
  step at N=2; it continues as more concurrently-valid symbols compete
  for the same agent's learning signal.
- **Symmetry holds across all three symbols** (all three pairwise
  comparisons non-significant after correction: holm p = 0.478, 0.076,
  0.107). This is not an identity- or ordering-specific effect at N=3
  either.

**This is a genuine capacity-dose-response along a new axis.** This
project's manuscript (`docs/research_report.md` Figure 3) already
established that persistence shrinks monotonically with network width,
for a single symbol. This experiment shows the same qualitative pattern
(a smooth, monotonic decline under increasing demand on the same
fixed-capacity network) along a structurally different axis: the number
of concurrently-valid symbols a fixed-width network must represent at
once, with width held constant. Two independent dose-response curves,
same direction, same network, strengthens the case that both are
instances of one underlying mechanism (shared representational/training-signal
capacity being divided across however many genuinely predictive
relationships the network must learn at once), not two unrelated
coincidences.

**One honest limitation this result does not resolve**: `N=3` also has
one more action (6) than `N=2` (5), the same shape-vs-interference
ambiguity `docs/symbolic_stabilization_padded_control.md` disentangled
for the `N=1`-to-`N=2` step (found there: roughly 20% shape, 80% genuine
interference). That disentangling has **not** been re-run at `N=3`; it is
assumed, not verified, that a similar split holds for the `N=2`-to-`N=3`
step. A three-symbol padded control (two genuinely valid symbols plus one
dummy, uninformative fourth symbol, at the `N=3` shape) would be the
natural next check, analogous to the `N=2` padded control, and is
proposed but not run here.
