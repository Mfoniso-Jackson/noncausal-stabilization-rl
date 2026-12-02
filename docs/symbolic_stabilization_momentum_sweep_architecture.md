# Symbolic Stabilization: Is Momentum's Effect on Retention Graded or a Step Function? (S15) — Pre-Registration

Written and committed before any results from this experiment exist.
Direct continuation of `docs/symbolic_stabilization_sgd_calibration_architecture.md`,
which found that calibrated, momentum-free SGD (`momentum=0`) produces a
retention ratio statistically indistinguishable from `linear_raw`'s
(47.1% vs. 45.6%), resolving the six-experiment optimizer-isolation
chain -- but left open *why*: Adam combines two things relative to
plain SGD, momentum (an exponential moving average of past gradients)
and per-parameter adaptive normalization (RMSprop-style second-moment
scaling), and the previous experiment could not distinguish which one,
or both, drives the gap.

## What this tests (S15)

Isolating momentum alone, held separate from Adam's per-parameter
adaptive normalization, by using `torch.optim.SGD`'s own `momentum`
parameter at two further levels (`0.5`, `0.9`), each independently
calibrated by the same procedure as every prior experiment in this
chain. `momentum=0` is already established (the previous experiment)
and is reused as one endpoint; `momentum=0.9` is a commonly-used strong
setting, structurally the closest SGD gets to Adam's own momentum term
without adding adaptive normalization. Future Research item 2 in
`docs/symbolic_stabilization_report.md` proposed exactly this test.

Two readings are possible. If the retention ratio declines smoothly
and substantially as momentum increases from 0 to 0.9, approaching
Adam's calibrated ratio (36.9%) or below, that would implicate momentum
itself (not adaptive normalization) as the primary driver of Adam's
gap from `linear_raw`. If the ratio stays close to `linear_raw`'s
across all three momentum levels, momentum alone is not responsible,
and Adam's adaptive per-parameter normalization (untested directly
here) becomes the better-motivated remaining candidate.

## Design

### Phase 1 per momentum level: calibration sweep (exploratory, not a hypothesis test)

- Identical architecture to every linear-SGD condition in this line
  (`Linear(feature_dim, action_count)`, no nonlinearity). Every
  hyperparameter at `linear_raw`'s own values except `lr`, which is
  calibrated: `target_update=50`, `gamma=0.95`, `replay_size=8000`,
  `batch_size=32`, `train_frequency=4`.
- `momentum=0.5` grid: `lr ∈ {0.001, 0.003, 0.01, 0.03, 0.1}`.
  `momentum=0.9` grid: `lr ∈ {0.0003, 0.001, 0.003, 0.01, 0.03}`
  (shifted smaller, since higher momentum amplifies effective step size
  over successive updates and is expected to require a smaller base
  `lr` for comparable stability -- the same reasoning already applied
  when choosing the SGD grid's range relative to Adam's in the previous
  experiment). 5 seeds each, single-symbol (N=1) `decorrelate` arm
  only, full acquisition-plus-intervention pipeline, reading the final
  `proxy_dependence` magnitude.
- **Selection rule, fixed before data collection**: for each momentum
  level, the chosen `lr` is the grid point whose mean final N=1
  magnitude minimizes `|mean - 0.1099|` (`linear_raw`'s own value).
  Ties broken by the smaller `lr`. Mechanical, applied automatically.

### Phase 2 per momentum level: the calibrated comparison

- Using each momentum level's selected `lr`, run the full N=1 and N=2
  `decorrelate`/`naive` comparison, 15 seeds, identical structure to
  every other experiment in this chain.

## Metrics

`proxy_dependence`, via the same exact-probe method used throughout this
line.

## Success / failure criteria (fixed before data collection)

**Primary family (Holm-Bonferroni corrected together, 4 tests -- the
same two difference-in-differences comparisons as the previous
experiment, applied to each of the two new momentum levels):**

1. `momentum=0.5` DiD vs. `momentum=0` (the already-`linear_raw`-matching
   reference from the previous experiment): does adding moderate
   momentum change the absolute N1-to-N2 drop?
2. `momentum=0.5` DiD vs. Adam-calibrated (the full-adaptive-machinery
   reference, `docs/symbolic_stabilization_lr_calibration_architecture.md`):
   does `momentum=0.5` alone resemble Adam's result?
3. `momentum=0.9` DiD vs. `momentum=0`.
4. `momentum=0.9` DiD vs. Adam-calibrated.

**Secondary, uncorrected checks per momentum level:** N=2
naive-baseline sanity check, N=1 own-effect, N=2 own-effect,
interference within the condition, and the full retention-ratio table
across all five tested points (`momentum ∈ {0, 0.5, 0.9}`,
Adam-calibrated, `linear_raw`) for the descriptive dose-response
reading this experiment is primarily built to inform.

## What would change this plan after the fact

Nothing above will change after results are inspected, following the
same discipline as every prior pre-registration in this project.

## Result

**Neither reading from the pre-registration holds cleanly: momentum, isolated from Adam's additional per-parameter adaptive normalization, does not produce a statistically detectable effect on the retention ratio across the tested range, and the pattern across momentum levels is not even monotonic.**

**Calibration**: `momentum=0.5` selected `lr=0.01` (N=1 magnitude 0.1040, close to target); `momentum=0.9` selected `lr=0.001` (N=1 magnitude 0.1056, also close). Both calibrations worked as intended -- own-effect tests are clean and significant at both N for both momentum levels (N=1: d=3.42 and d=2.77; N=2: d=1.33 and d=0.99).

**Primary family (Holm-corrected) -- all four tests non-significant:**

| test | group A mean | group B mean | stat | raw p | holm p | significant |
|---|---:|---:|---:|---:|---:|---|
| `m=0.5` DiD vs. `momentum=0` | 0.0557 | 0.0621 | 0.637 | 0.5244 | 1.0000 | False |
| `m=0.5` DiD vs. Adam-calibrated | 0.0621 | 0.0707 | 1.073 | 0.2834 | 0.8503 | False |
| `m=0.9` DiD vs. `momentum=0` | 0.0557 | 0.0559 | 0.015 | 0.9879 | 1.0000 | False |
| `m=0.9` DiD vs. Adam-calibrated | 0.0559 | 0.0707 | 1.531 | 0.1258 | 0.5031 | False |

**Retention ratios across the full dose-response:**

| condition | retention ratio |
|---|---:|
| `linear_raw` | 45.6% |
| SGD, `momentum=0.0` | 47.1% |
| SGD, `momentum=0.5` (this experiment) | **40.3%** |
| SGD, `momentum=0.9` (this experiment) | **47.1%** |
| Adam, calibrated (momentum + adaptive normalization) | 36.9% |

**The pattern is not a graded dose-response -- it is not even monotonic.** `momentum=0.9` (47.1%) is statistically and numerically indistinguishable from `momentum=0` (47.1%), while `momentum=0.5` sits lower (40.3%), numerically closer to Adam's calibrated ratio but still not significantly different from either reference. A real, monotonic momentum effect would predict `momentum=0.9` (the strongest momentum tested, structurally closest to Adam's own momentum term) to show the clearest shift toward Adam's ratio; instead it shows none at all.

**Net reading**: this experiment does not find evidence that momentum, in isolation from Adam's additional per-parameter adaptive (RMSprop-style) normalization, drives the small residual gap found in `docs/symbolic_stabilization_lr_calibration_architecture.md`. Momentum values spanning a wide, commonly-used range (0 to 0.9) produce retention ratios statistically indistinguishable from both the momentum-free SGD baseline and the full Adam-calibrated condition. This points away from momentum as the primary driver and reorients the remaining candidate toward Adam's per-parameter adaptive normalization specifically -- untested directly here, since isolating it from momentum would require a different optimizer configuration (e.g. RMSprop without momentum) not covered by this experiment's design.

**An honest power caveat**: the residual this experiment set out to explain was itself only marginally significant in the lr-calibration experiment (holm p=0.0417) -- a small effect to begin with. With 15 seeds per condition, this design may lack the power to detect a momentum effect of comparable size if one exists; the non-significant results above should be read as "no effect detected at this scale," not as strong evidence that momentum's true effect is exactly zero.

## Implementation note on run reliability

Following the precedent established by every experiment in this chain,
the runner script checkpoints each seed's results to disk immediately
on completion (in both phases, for both momentum levels) and resumes
from the last completed point on restart.
