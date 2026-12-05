# Symbolic Stabilization: A Higher-Powered Repeat of the RMSprop Isolation Test (S22), Pre-Registration

Written and committed before any results from this experiment exist.
Direct continuation of `docs/symbolic_stabilization_rmsprop_isolation_architecture.md`
(S17, Section 7.20), whose central finding was genuinely ambiguous by
its own pre-registered standard: momentum-free RMSprop's retention
ratio landed almost exactly on Adam's own (36.6% vs. 36.9%), well below
the SGD/`linear_raw` pair (47.1%/45.6%) -- the numerical pattern S17
predicted -- but the formal pre-registered test against momentum-free
SGD (`S17_DiD_vs_SGD_momentum0`) narrowly missed significance at 15
seeds (z=1.900, p=0.0574, holm p=0.0574). `docs/symbolic_stabilization_report.md`
Future Research item 2 names exactly this as open: "a higher-powered
repeat of the same aggregate comparison at more seeds." This follows
the precedent already established in this project's own history for
exactly this situation: Section 7.9's absolute-vs-proportional
ambiguity was resolved not by reasoning harder about the existing
15-seed data, but by re-collecting all compared cells fresh at 40 seeds
(`docs/symbolic_stabilization_proportional_interference_uncertainty.md`,
Section 7.23/S20). This experiment applies that same fix to S17.

## What this tests

Hypothesis S22: identical to S17 -- Adam's per-parameter adaptive
(RMSprop-style) normalization, isolated from momentum, explains the
residual gap left after Sections 7.17/7.18 (i.e. momentum-free RMSprop
differs significantly from momentum-free SGD, implicating adaptive
normalization) -- now tested with enough seeds to resolve S17's own
near-miss decisively rather than leaving it as "suggestive, not
decisive."

## Design

- Identical architecture and training loop to every optimizer-isolation
  experiment in this chain (bare `LinearQNet`, single `nn.Linear`
  layer; replay buffer; target network; `TARGET_UPDATE=50`,
  `TRAIN_FREQUENCY=4`; gradient clipping at 5.0; `SmoothL1Loss`).
- Reuses `LinearSGDAgentWrapper`
  (`experiments/symbolic_stabilization_sgd_calibration_architecture_experiment.py`)
  and `LinearRMSpropAgentWrapper`
  (`experiments/symbolic_stabilization_rmsprop_isolation_architecture_experiment.py`)
  unchanged.
- **No recalibration.** Both conditions' learning rates were already
  selected by a fixed, mechanical rule and are already documented:
  SGD momentum=0, `lr=0.01` (S14, Section 7.17); RMSprop momentum=0,
  `lr=0.0003` (S17, Section 7.20). Recalibrating would not change
  these (the selection rule is deterministic given the same grid), so
  only Phase 2 (the main N1/N2 comparison) is repeated here, not Phase
  1 (the calibration sweep).
- **40 seeds per condition** (not this chain's usual 15), run fresh for
  *both* SGD momentum=0 and RMSprop momentum=0 -- deliberately not
  reusing either condition's originally-committed 15-seed summaries,
  for the same reason Section 7.23/S20 did not reuse Section 7.9's
  committed cells: a test that is already known to be near the
  significance threshold needs fresh, adequately-powered data for
  *both* compared groups, not just one, or the combined standard error
  in the difference-in-differences calculation is still dominated by
  whichever group stays at 15 seeds.
- `linear_raw`'s own data (used only for the already-decisive
  `S22_DiD_vs_linear_raw` continuity check, not the test being
  re-powered) is reused unchanged from its original 15-seed committed
  summaries -- that comparison was never the ambiguous one, and
  `linear_raw` is not under test here.
- Each condition: N=1 and N=2 (`cue_validities=[0.95]` /
  `[0.95, 0.95]`), decorrelate and naive arms, identical acquisition
  (3,000 episodes) and intervention (1,500 episodes) budgets to every
  other experiment in this chain. Results checkpointed per
  (condition, seed) given the doubled seed count across two conditions.

## Metrics

`proxy_dependence` for symbol 0, via the same exact-probe method used
throughout this line.

## Success / failure criteria (fixed before data collection)

**Primary (1 test, no correction needed for a single-test family)**:

1. **`S22_DiD_vs_SGD_momentum0`**: difference-in-differences between
   RMSprop momentum=0's N1-to-N2 drop (40 seeds, fresh) and SGD
   momentum=0's N1-to-N2 drop (40 seeds, fresh). A significant result
   at this power means adaptive normalization alone moves the
   retention ratio away from SGD's, resolving S17 in the "supported"
   direction decisively. A non-significant result at 40 seeds (not 15)
   would be a materially stronger "not supported" verdict than S17's
   own near-miss, since the same effect size that produced p=0.0574 at
   15 seeds would be expected to reach significance at 40 if it were
   real and stable -- a non-significant result here would suggest the
   original near-miss was closer to noise than to an underpowered real
   effect.

**Secondary (uncorrected, descriptive, matching this chain's established
reporting style)**:

2. `S22_DiD_vs_linear_raw`: continuity check against S17's own
   already-decisive result (reusing `linear_raw`'s original committed
   data).
3. N1 own-effect, N2 own-effect, and N2-vs-N1 interference checks for
   each of the two freshly-collected conditions (4 checks total).

## What would change this plan after the fact

Nothing above will change after results are inspected, following the
same discipline as every prior pre-registration in this project.

## Result

**The near-miss resolves decisively in the "supported" direction.**
`S22_DiD_vs_SGD_momentum0` is significant at 40 seeds (z=2.501,
p=0.0124), where the identical comparison at 15 seeds (S17) landed at
p=0.0574. Criterion 1 is met in the direction S17's own numerical
pattern already suggested but could not decisively confirm: adaptive
normalization, isolated from momentum, does move the retention ratio
significantly away from momentum-free SGD's.

The retention ratios at this larger sample sharpen, not just confirm,
the original pattern:

| condition | N1 | N2 | retention ratio |
|---|---:|---:|---:|
| `linear_raw` (delta rule, 15 seeds, reused) | 0.1099 | 0.0501 | 45.57% |
| SGD, momentum=0, lr=0.01 (40 seeds, fresh) | 0.1088 | 0.0500 | 45.96% |
| RMSprop, momentum=0, lr=0.0003 (40 seeds, fresh) | 0.1157 | 0.0432 | 37.33% |

SGD momentum=0's ratio at 40 seeds (45.96%) lands even closer to
`linear_raw`'s own (45.57%) than the original 15-seed estimate did
(47.1%), while RMSprop momentum=0's ratio (37.33%) remains close to
Adam's own (36.9%) -- the same qualitative pattern S17 found, now
backed by a decisive rather than suggestive formal test. All five
secondary checks (the `linear_raw` continuity check and four own-
effect/interference checks) replicate cleanly at the larger sample,
every one at p<0.001.

**Net reading**: Future Research item 2's "higher-powered repeat"
thread is closed. Adam's per-parameter adaptive normalization, isolated
from momentum, is now decisively implicated as the specific mechanistic
driver of the retention-ratio residual this project's optimizer-
isolation chain has pursued since Section 7.16. The chain's other open
thread -- inspecting per-weight update trajectories directly, rather
than inferring the mechanism only from aggregate retention ratios --
remains untested.
