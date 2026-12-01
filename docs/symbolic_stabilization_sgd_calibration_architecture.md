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

## Implementation note on run reliability

Following the precedent established by every architecture-generalization
experiment in this line, the runner script checkpoints each seed's
results to disk immediately on completion (in both phases) and resumes
from the last completed point on restart.
