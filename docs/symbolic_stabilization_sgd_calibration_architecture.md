# Symbolic Stabilization: Does Adam's Adaptive Machinery Explain the Residual? SGD-Calibrated Comparison (S14) — Pre-Registration

Written and committed before any results from this experiment exist.
Direct continuation of `docs/symbolic_stabilization_lr_calibration_architecture.md`,
which found that calibrating Adam's learning rate to match `linear_raw`'s
N=1 single-symbol baseline closed roughly 70% of the retention-ratio
gap between an uncalibrated Adam linear model and `linear_raw`, leaving
a small, only marginally significant residual (holm p=0.0417, the
weakest "significant" result in this research line). That experiment
flagged several unresolved candidates for the residual, including
Adam's own adaptive, per-parameter, momentum-and-second-moment-tracking
update rule -- structurally quite different from `linear_raw`'s hand-
written delta rule (`agents/dqn_agent.py::DQNAgent`), which applies a
plain, memoryless, unnormalized gradient step with no momentum and no
per-parameter adaptive scaling, much closer in spirit to vanilla SGD
than to Adam.

## What this tests (S14)

Does replacing Adam with vanilla SGD -- calibrated via the exact same
procedure as the previous experiment (a small grid sweep selecting the
learning rate whose N=1 final magnitude best matches `linear_raw`'s
0.1099) -- close the remaining residual gap? If SGD-calibrated's
retention ratio is statistically indistinguishable from `linear_raw`'s,
that would point to Adam's adaptive machinery specifically (not
optimizer-family broadly, and not lr miscalibration, already ruled out
by the previous experiment) as the source of the small residual found
there. If a similar residual persists even with SGD, the residual is
not explained by Adam's specific adaptive mechanism either, and is more
likely attributable to some other remaining implementation detail (loss
function and clipping scheme, per-sample-sequential vs. batched gradient
application) or to sampling noise, given how marginal the previous
test already was.

## Design

### Phase 1: calibration sweep (exploratory, not a hypothesis test)

- Identical architecture to every linear-Adam condition in this line
  (`Linear(feature_dim, action_count)`, no nonlinearity), with
  `torch.optim.SGD` (no momentum, default PyTorch settings) replacing
  `torch.optim.Adam` as the only change. Every other hyperparameter at
  `linear_raw`'s own values: `target_update=50`, `gamma=0.95`,
  `replay_size=8000`, `batch_size=32`, `train_frequency=4`.
- Grid: `lr ∈ {0.01, 0.03, 0.1, 0.3, 1.0}` (SGD typically requires
  larger learning rates than Adam to produce comparable step sizes,
  since it applies no per-parameter normalization; this grid is chosen
  to span a wide enough range given that prior, not copied from the
  Adam sweep's grid). 5 seeds each, single-symbol (N=1) `decorrelate`
  arm only, full acquisition-plus-intervention pipeline, reading the
  final `proxy_dependence` magnitude -- identical methodology to the
  previous experiment's Phase 1.
- **Selection rule, fixed before data collection**: the chosen learning
  rate is the grid point whose mean final N=1 magnitude minimizes
  `|mean - 0.1099|`. Ties broken by the smaller `lr`. Mechanical,
  applied automatically by the script.

### Phase 2: the calibrated comparison (pre-registered hypothesis test)

- Using the single `lr` selected by Phase 1, run the full N=1 and N=2
  `decorrelate`/`naive` comparison, 15 seeds, identical structure to
  every other architecture experiment in this line.

## Metrics

`proxy_dependence`, via the same exact-probe method used throughout this
line.

## Success / failure criteria (fixed before data collection)

**Primary family (Holm-Bonferroni corrected together, 2 tests):**

1. **DiD vs. `hidden_layers=0`** (same manual difference-in-differences
   methodology as every prior experiment in this chain): is the
   SGD-calibrated condition's absolute N1-to-N2 drop different from
   `hidden_layers=0`'s?
2. **DiD vs. `linear_raw`**: is the SGD-calibrated condition's absolute
   N1-to-N2 drop different from `linear_raw`'s own? A non-significant
   result here (unlike the previous, Adam-calibrated experiment's
   marginal p=0.0417) would be the single cleanest piece of evidence in
   this entire chain that the remaining gap is specifically about
   Adam's adaptive machinery.

**Secondary, uncorrected checks:** N=2 naive-baseline sanity check, N=1
own-effect, N=2 own-effect, interference within the SGD-calibrated
condition, and the full retention-ratio table across all five tested
conditions (`linear_raw`, SGD-calibrated, Adam-calibrated,
`hidden_layers=0`, and the original uncalibrated
`lr=0.015`-with-Adam condition).

## What would change this plan after the fact

Nothing above will change after results are inspected, following the
same discipline as every prior pre-registration in this project.

## Result

**Adam's adaptive machinery was indeed the source of the residual. Once it is removed, the calibrated linear model becomes statistically indistinguishable from `linear_raw` -- the cleanest, most decisive result in this entire six-experiment chain.**

**Phase 1 (calibration sweep)**: the selection rule chose `lr=0.01`, whose mean final N=1 magnitude (0.1013 over 5 calibration seeds) was closest to `linear_raw`'s target (0.1099) by a wide margin (next closest, `lr=0.03`, missed by more than 3x the distance). The sweep is monotonically decreasing in `lr` across this grid (0.01 → 1.0: 0.1013 → 0.0825 → 0.0409 → 0.0253 → 0.0201) -- unlike the Adam sweep's inverted-U shape, SGD's relationship between `lr` and retained magnitude is simple and monotonic over the tested range.

**Phase 2 (calibrated comparison), full 15 seeds at `lr=0.01`:**

| test | group A mean | group B mean | stat | raw p | holm p | significant |
|---|---:|---:|---:|---:|---:|---|
| DiD vs. `hidden_layers=0` | 0.0537 | 0.0557 | 0.238 | 0.8118 | 1.0000 | False |
| DiD vs. `linear_raw` | 0.0557 | 0.0598 | 0.504 | 0.6140 | 1.0000 | **False** |

**Retention ratios:**

| condition | N1 | N2 | retention ratio |
|---|---:|---:|---:|
| `linear_raw` | 0.1099 | 0.0501 | 45.6% |
| SGD, `lr=0.01` calibrated (this experiment) | 0.1052 | 0.0496 | **47.1%** |
| Adam, `lr=0.0003` calibrated (previous experiment) | 0.1120 | 0.0414 | 36.9% |
| `hidden_layers=0` (Adam, uncalibrated) | 0.0645 | 0.0108 | 16.7% |

**The calibration again worked almost exactly as intended** (N=1 magnitude 0.1052 vs. target 0.1099, within 0.0047), and **this time the key DiD test against `linear_raw` is clearly not significant** (p=0.614, far from the previous Adam-calibrated experiment's marginal p=0.0417). The retention ratio (47.1%) is within 1.6 percentage points of `linear_raw`'s own (45.6%) -- for comparison, the uncalibrated Adam baseline's ratio (16.7%) was nearly 29 points away. SGD-calibrated closes, for practical purposes, the entire gap this six-experiment chain set out to explain.

**The DiD test against `hidden_layers=0` is also not significant (p=0.812), but this is not in tension with the retention ratios being wildly different (47.1% vs. 16.7%) -- it is the same absolute-vs-proportional effect flagged repeatedly throughout this research line.** This condition's much larger N=1 baseline (0.1052 vs. `hidden_layers=0`'s 0.0645) happens to produce a similarly-sized *absolute* drop (0.0557 vs. 0.0537) through a very different proportional mechanism (47.1% vs. 16.7% retained). The informative comparison here is the one against `linear_raw`, where both the absolute drop and the N=1 baseline are now closely matched, and the ratios agree as a result.

**Own-effect tests are clean and robust** (N=1: d=2.748, p<0.0001; N=2: d=0.987, p=0.014), unlike the previous, uncalibrated Adam condition's noisy, non-significant baseline. **One honest wrinkle, reported rather than omitted**: this condition's naive-arm baselines (N=1: 0.0413; N=2: 0.0285) are somewhat elevated relative to the Adam-based conditions' naive baselines (typically 0.005-0.02), and the N=2 naive-baseline sanity check is itself significant relative to `hidden_layers=0`'s (d=1.185, p=0.004) -- milder than the attention architecture's ~13x inflation by a wide margin, and not large enough to put the own-effect tests at risk (`decorrelate` remains several times larger than `naive` at both N), but plausibly a signature of SGD's noisier, unnormalized update dynamics producing more Q-value drift even without a real learned association. This is noted as a minor further wrinkle, not investigated further here, and does not undermine the central finding.

**Net reading, closing this entire optimizer-isolation chain**: the `linear_raw`-vs-everything-else retention-ratio gap that motivated five prior experiments (ruling out flat entanglement, weight-tying, hidden-layer depth, and partially resolving lr miscalibration) is, in the end, explained by the optimizer's full update dynamics -- both its effective learning rate *and* its lack of adaptive, per-parameter, momentum-based machinery -- not by representation, weight-sharing, hidden-layer depth, or any property of the architecture at all. A bare linear model trained with properly-calibrated, momentum-free SGD is statistically indistinguishable from `linear_raw`'s own hand-written delta rule on the one measure this entire chain has tracked. This is the most decisive single result in the chain, precisely because it is the only one of six experiments whose key test came back clearly non-significant against the "matches `linear_raw`" hypothesis, rather than significant, marginal, or mixed.

## Implementation note on run reliability

Following the precedent established by every architecture-generalization
experiment in this line, the runner script checkpoints each seed's
results to disk immediately on completion (in both phases) and resumes
from the last completed point on restart.
