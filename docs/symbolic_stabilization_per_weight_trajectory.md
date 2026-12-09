# Per-Weight Update Trajectory Inspection (S23): SGD vs. RMSprop, Momentum=0

Written and committed before any results from this experiment exist.

## Why

Future Research item 2 is decisively closed at the aggregate level
(Section 7.26, S22): Adam's adaptive per-parameter normalization, not
momentum, drives the N=2 retention-ratio residual from `linear_raw`.
That conclusion rests entirely on one number per run -- the final
`|proxy_dependence|` after the full 1500-episode intervention phase.
This experiment inspects the mechanism directly, during training,
rather than only at the endpoint.

**Direction, read directly off S22's own numbers rather than assumed.**
S22's N=2 own-effect means (40 seeds, `reports/symbolic_stabilization_rmsprop_isolation_repeat_report.md`)
show RMSprop's final dependence (0.0432) *lower* than SGD's (0.0500)
in the two-symbol, interference condition -- RMSprop decorrelates the
targeted symbol *more* completely than SGD when a second, still-valid
symbol is present, not less. (At N=1, with no interference, the
pattern reverses: RMSprop's dependence, 0.1157, is *higher* than
SGD's, 0.1088 -- it is specifically the combination with interference
that flips the sign, which is exactly what the N2/N1 ratio comparison
in S14/S17/S22 was built to isolate.) The question this experiment
asks is therefore: does the decorrelated symbol's own input weight
shrink *faster* under RMSprop than under SGD over the course of the
N=2 intervention phase, consistent with adaptive per-parameter
normalization avoiding the vanishing-step plateau that momentum-free
SGD's raw-gradient-proportional updates are prone to as the symbol's
own gradient signal weakens -- letting the weight continue moving
toward zero instead of stalling partway there?

## Design

- **Reused unchanged**: `LinearSGDAgentWrapper`
  (`experiments/symbolic_stabilization_sgd_calibration_architecture_experiment.py`,
  lr=0.01, S14's own selected value) and `LinearRMSpropAgentWrapper`
  (`experiments/symbolic_stabilization_rmsprop_isolation_architecture_experiment.py`,
  lr=0.0003, S17's own selected value), both momentum=0. Neither
  wrapper's code is modified -- no behavior changes. `make_env`,
  `train_episode`, `epsilon_schedule`, `ACQUISITION_EPISODES`,
  `NUM_BLOCKS` (30), `BLOCK_SIZE` (50), `INTERVENTION_EPSILON` all
  reused unchanged from `experiments/symbolic_stabilization_neural_architecture_experiment.py`.
- **N=2 only, target_symbol=0, validity=0.95** -- the exact condition
  (`cue_validities=[0.95, 0.95]`) in which S22 found the decisive
  SGD-vs-RMSprop difference. The `decorrelate` arm only: this
  experiment inspects training dynamics within a single arm, not a
  decorrelate-vs-naive comparison, so no naive arm is run.
- **Instrumentation, added purely externally via a gradient hook and
  weight snapshots -- no wrapper code is touched**: a
  `register_hook` on `agent.online.linear.weight` captures the
  gradient column for the decorrelated symbol's input feature
  (feature index `1 + target_symbol`, per
  `env/multi_symbol_cue_validity_env.py`'s `observation_vector()`
  layout: `[phase_norm, cue_bit_0, ..., cue_bit_{N-1}, ...]`) on every
  `loss.backward()` call during the intervention phase, without
  modifying the gradient. At each of the 30 block boundaries, the
  weight column itself (`agent.online.linear.weight.detach()[:, 1 +
  target_symbol]`) is snapshotted (read-only, after that block's
  training, before the next).
- **Checkpoints, fixed before data collection**: blocks 5, 15, and 30
  (early, mid, and the full-intervention endpoint, out of 30 total),
  evenly spanning the intervention phase without cherry-picking after
  seeing the data.
- **Seeds**: 30 per optimizer (matching S22's and S20's higher-powered
  convention, not the earlier 15-seed default, since this is a new
  comparison without prior-seed-count precedent to reuse).

## Metrics

- **Primary: retained weight-column norm fraction.** At each
  checkpoint block, `||weight_col_t|| / ||weight_col_0||`, where
  `weight_col_0` is the column's norm at the start of the intervention
  phase (end of acquisition). This is the per-weight analogue of the
  aggregate retention ratio S22 already confirmed, now observed as a
  trajectory rather than only at the final endpoint.
- **Secondary, descriptive, not corrected or used for the primary
  verdict: per-block mean gradient-column L2 norm** (the average, over
  all `train_step` calls within a block, of `||grad_col||` captured by
  the hook). Reported to check whether any retained-fraction
  difference reflects the optimizers responding differently to a
  similarly-shrinking gradient signal (supporting the adaptive-
  normalization mechanism) or instead reflects the two agents simply
  experiencing differently-sized gradients (a confound, not the
  mechanism under test).

## Success / failure criteria (fixed before data collection)

The 3 checkpoints (blocks 5, 15, 30) form one Holm-Bonferroni corrected
family for the primary metric, per
`docs/multiple_comparison_correction.md`'s policy. **Supported** if
SGD's retained-fraction mean is significantly larger than RMSprop's
(Holm-corrected p < 0.05) at the late checkpoint (block 30) -- i.e.
RMSprop's weight shrinks faster/further, matching the direction
already decisively confirmed in aggregate by S22's N=2 own-effect
comparison (RMSprop 0.0432 < SGD 0.0500). Blocks 5 and 15 are reported
in the same corrected family to show *when* the trajectories diverge,
not treated as independent pass/fail hypotheses.

The secondary gradient-norm metric is not held to a significance
threshold and does not change the primary verdict either way; it is
reported for mechanistic interpretation only, exactly as the
diagnostic checks elsewhere in this lineage (e.g. the PPO
entropy-collapse and grid exploration-schedule diagnostics) are
reported without a corrected significance test of their own.

Null or non-surviving results at any checkpoint are valid, reportable
outcomes.

## What would change this plan after the fact

Nothing above will change after results are inspected, per the
discipline followed throughout this lineage.
