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

## Implementation note on run reliability

Following the precedent established by every architecture-generalization
experiment in this line, the runner script checkpoints each seed's
results to disk immediately on completion (in both phases) and resumes
from the last completed point on restart.
