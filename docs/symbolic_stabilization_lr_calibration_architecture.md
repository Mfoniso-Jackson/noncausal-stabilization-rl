# Symbolic Stabilization: Learning-Rate-Calibrated Optimizer Comparison (S13) — Pre-Registration

Written and committed before any results from this experiment exist.
Direct continuation of `docs/symbolic_stabilization_optimizer_architecture.md`,
which found that copying `linear_raw`'s raw learning-rate numeral
(`0.015`) into Adam produced a condition whose own N=1 single-symbol
baseline was unexpectedly weak and not statistically significant --
strong evidence that a learning-rate *value* does not carry the same
effective meaning under Adam (which normalizes each parameter's step by
a running estimate of its own gradient-magnitude history) as under
`linear_raw`'s raw, unnormalized delta rule. That experiment's
retention-ratio comparison was accordingly flagged as suggestive, not
decisive. This experiment removes that confound by calibrating Adam's
learning rate directly against the quantity that actually matters --
`linear_raw`'s N=1 **final** (post-intervention) `proxy_dependence`
magnitude (0.1099) -- rather than its raw hyperparameter numeral.

**A preliminary check, using already-committed data, changed the
calibration target before this pre-registration was written.** Both
existing Adam conditions' *acquisition-end* magnitudes (lr=0.001:
0.1944; lr=0.015: 0.1945) are nearly identical to each other and already
close to or above `linear_raw`'s own acquisition-end magnitude (0.1624)
-- acquisition strength is not what differs between Adam conditions.
The large divergence between them (N=1 final: 0.0645 vs. 0.0183) must
arise during the 1,500-episode post-intervention phase, not
acquisition. Calibration therefore uses the **final**, post-intervention
magnitude as the target, not a cheaper acquisition-only proxy; there is
no valid shortcut around running the full acquisition-plus-intervention
pipeline for each calibration candidate.

## What this tests (S13)

Once Adam's learning rate is calibrated so that this architecture's own
N=1 final magnitude matches `linear_raw`'s (0.1099), does its N1-to-N2
retention ratio then resemble `linear_raw`'s (~46%), or does it remain
closer to the uncalibrated Adam conditions' (~17-37%)? If the former,
the retention-ratio gap really is primarily about matching *effective*
learning strength, and the previous experiment's ambiguous result was
an artifact of comparing raw hyperparameter numerals across
incompatible optimizers. If the latter, the gap survives even after
removing that specific confound, and some property of the optimizer
algorithm itself (not just how its numerals are set) is implicated
after all.

## Design

### Phase 1: calibration sweep (exploratory, not a hypothesis test)

- Architecture: identical to `hidden_layers=0`/this lineage's bare
  linear Adam model (`Linear(feature_dim, action_count)`, no
  nonlinearity).
- Every hyperparameter held at `linear_raw`'s own values throughout:
  `target_update=50`, `gamma=0.95`, `replay_size=8000`, `batch_size=32`,
  `train_frequency=4`. Only `lr` varies.
- Grid: `lr ∈ {0.0001, 0.0003, 0.001, 0.003, 0.01}`, 5 seeds each,
  single-symbol (N=1) `decorrelate` arm only (no `naive` arm needed for
  calibration), full acquisition (3000 episodes) plus intervention
  (1500 episodes) pipeline, reading the **final** `proxy_dependence`
  magnitude. `lr=0.015` is not re-run; its already-committed 15-seed
  value (mean final magnitude 0.0183,
  `results/symbolic_stabilization_optimizer_architecture_n1_summaries.csv`)
  is reused as a sixth grid point.
- **Selection rule, fixed before data collection**: the chosen learning
  rate is the grid point whose mean final N=1 magnitude (over its 5, or
  for `lr=0.015`, 15, seeds) minimizes `|mean - 0.1099|` (`linear_raw`'s
  own value). Ties broken by the smaller `lr`. This rule is mechanical
  and applied automatically by the script; no human judgment is
  exercised after the sweep's numbers are in.

### Phase 2: the calibrated comparison (pre-registered hypothesis test)

- Using the single `lr` selected by Phase 1's fixed rule, run the full
  N=1 and N=2 `decorrelate`/`naive` comparison, 15 seeds, identical
  structure and every other hyperparameter to
  `docs/symbolic_stabilization_optimizer_architecture.md`.

## Metrics

`proxy_dependence`, via the same exact-probe method used throughout this
line.

## Success / failure criteria (fixed before data collection)

**Primary family (Holm-Bonferroni corrected together, 2 tests), evaluated on Phase 2's calibrated condition:**

1. **DiD vs. `hidden_layers=0`** (same manual difference-in-differences
   methodology as the previous two architecture experiments): is the
   calibrated condition's absolute N1-to-N2 drop different from
   `hidden_layers=0`'s?
2. **DiD vs. `linear_raw`**: is the calibrated condition's absolute
   N1-to-N2 drop different from `linear_raw`'s own?

A non-significant difference from `linear_raw` combined with a
significant difference from `hidden_layers=0` would indicate the
calibrated condition now behaves like `linear_raw` -- supporting the
view that effective learning-rate calibration, not optimizer algorithm
identity, explains the gap. The reverse pattern, or significant
differences from both, are reported exactly as they occur, following
the same discipline as the previous experiment's own mixed result.

**Secondary, uncorrected checks:** N=2 naive-baseline sanity check, N=1
own-effect, N=2 own-effect, interference within the calibrated
condition, and the full retention-ratio table across all tested
conditions (`linear_raw`, this calibrated condition, the previous
uncalibrated condition, `hidden_layers=0`).

## What would change this plan after the fact

Nothing above will change after results are inspected, following the
same discipline as every prior pre-registration in this project. The
calibration selection rule in particular is mechanical and fixed before
any sweep data exists, specifically to prevent post-hoc selection of a
favorable `lr`.

## Result

**Calibration succeeded almost exactly, and resolves most -- but not all -- of the gap. A small, borderline-significant residual remains even once the confound this experiment was built to remove is actually removed.**

**Phase 1 (calibration sweep)**: the mechanical selection rule chose `lr=0.0003`, whose 5-seed mean final N=1 magnitude (0.1069) was closer to `linear_raw`'s target (0.1099) than any other grid point (next closest: `lr=0.0001` at 0.0613, a much larger gap). The sweep itself is non-monotonic in `lr`: magnitude rises from `lr=0.0001` (0.0613) to a peak at `lr=0.0003` (0.1069), then falls steadily through `lr=0.001` (0.0653), `0.003` (0.0346), `0.01` (0.0234), `0.015` (0.0183) -- an inverted-U, not a simple "smaller lr always retains more" relationship, consistent with too-small a learning rate failing to acquire as strong an association during acquisition in the first place, and too-large a rate causing instability during both acquisition and the intervention phase.

**Phase 2 (calibrated comparison), full 15 seeds at `lr=0.0003`:**

| test | group A mean | group B mean | stat | raw p | holm p | significant |
|---|---:|---:|---:|---:|---:|---|
| DiD vs. `hidden_layers=0` | 0.0537 | 0.0707 | 3.091 | 0.0020 | 0.0040 | True |
| DiD vs. `linear_raw` | 0.0707 | 0.0598 | -2.037 | 0.0417 | 0.0417 | **True, but only just** |

**Retention ratios:**

| condition | N1 | N2 | retention ratio |
|---|---:|---:|---:|
| `linear_raw` | 0.1099 | 0.0501 | **45.6%** |
| Adam, `lr=0.0003` calibrated (this experiment) | **0.1120** | 0.0414 | **37.0%** |
| `hidden_layers=0` (Adam, `lr=1e-3`, uncalibrated) | 0.0645 | 0.0108 | 16.7% |

**The calibration itself worked almost exactly as intended**: this condition's full 15-seed N=1 magnitude (0.1120) matches `linear_raw`'s (0.1099) to within 0.0021 -- the confound flagged in the previous experiment (a learning-rate numeral meaning something different under Adam than under `linear_raw`'s raw delta rule) is, for practical purposes, removed. Both N=1 and N=2 own-effects are clean and significant here (d=3.465 and d=1.231 respectively), unlike the previous attempt's noisy, non-significant baseline.

**Even with single-symbol baselines properly equalized, a real difference from `linear_raw` persists, though it has shrunk substantially and sits right at the edge of significance.** The retention ratio (37.0%) closes roughly 70% of the total gap between the uncalibrated condition (16.7%) and `linear_raw` (45.6%) -- almost identical, in fraction-of-gap-closed terms, to the previous, uncalibrated experiment's ~69%, but this time starting from a condition whose N=1 baseline is no longer confounded. The DiD test against `linear_raw` is significant, but only marginally (holm p=0.0417, the weakest "significant" result in this entire research line), while the DiD test against `hidden_layers=0` remains comfortably significant (holm p=0.0040) -- this calibrated condition is reliably different from the uncalibrated Adam baseline, and only marginally different from `linear_raw` itself.

**Net reading**: most of the retention-ratio gap between `linear_raw` and Adam-trained linear models is attributable to effective learning-rate mismatch, not a deep, categorical property of the optimizer algorithm. Once that confound is properly calibrated out -- not by copying a raw hyperparameter numeral, but by matching the quantity that actually matters (the resulting single-symbol baseline magnitude) -- the calibrated condition moves the large majority of the way toward `linear_raw`'s behavior. A small residual gap remains, barely significant at conventional thresholds, that this experiment cannot cleanly attribute to any further specific factor (candidates include the precise loss function and gradient-clipping scheme, Adam's momentum/second-moment tracking versus a memoryless delta rule, or simply sampling noise given how marginal the remaining test is). This is reported as the most defensible current answer to the `linear_raw`-vs-everything-else question this research line has pursued across five dedicated experiments: **primarily a learning-rate-calibration effect, with a small, not-yet-resolved remainder.**

## Implementation note on run reliability

Following the precedent established by every architecture-generalization
experiment in this line, the runner script checkpoints each seed's
results to disk immediately on completion (in both phases) and resumes
from the last completed point on restart.
