# Symbolic Stabilization: Explicit Per-Symbol Representation, Take 2 (Independent Experts) — Pre-Registration

Written and committed before any results from this experiment exist.
Direct continuation of `docs/symbolic_stabilization_attention_architecture.md`,
whose own diagnostic addendum found that its attempt at "explicit
per-symbol representation" failed not because of self-attention, but
because its per-symbol embedding was **weight-tied** across symbols:
training on a genuinely-valid symbol taught the shared embedding
function to be broadly cue-sensitive, and that sensitivity leaked into
every other symbol's token through the identical weights -- including
the decorrelated symbol's, which was never predictive. That diagnostic
gave a concrete, actionable design constraint this experiment applies
directly: **no parameters shared across symbols anywhere before
combination.**

## What this tests

The same underlying question as the first attempt (S10 from
`docs/symbolic_stabilization_report.md`): is capacity-sharing
interference a property of the shared value-function/credit-assignment
process itself, or partly an artifact of flat/entangled input
representations? This time, each symbol gets a genuinely independent
(non-shared) sub-network, so training on one symbol's validity cannot
directly alter the weights used to process any other symbol's input --
ruling out the specific failure mode just diagnosed by construction,
not just by hope.

## Design

- Environment: `MultiSymbolCueValidityEnv`, `cue_validities=[0.95]` (N=1)
  and `cue_validities=[0.95, 0.95]` (N=2), identical to every
  architecture-generalization experiment in this line.
- Agent: a new `MultiSymbolExpertsAgentWrapper`:
  1. **Independent per-symbol experts**: symbol `i` gets its own,
     completely separate `Linear(6, 32)` + ReLU sub-network (an
     `nn.ModuleList` of `N` independently-initialized, independently-
     trained modules -- zero shared parameters across symbols). Each
     expert sees only its own symbol's token (`[cue_bit_i, phase_norm,
     target_flag, pre_target_flag, sin_phase, cos_phase]`, same
     tokenization as the attention experiment, reused unchanged via
     import).
  2. **Combination by plain summation**, not a learned gate: the N
     experts' 32-dimensional outputs are summed into one vector. A
     learned gate was deliberately rejected for this design -- it would
     itself be a new shared/trainable component sitting between
     per-symbol information and the final output, reintroducing exactly
     the kind of cross-symbol parameter-sharing risk this experiment is
     built to avoid. Summation has no trainable parameters of its own.
  3. **Shared Q-head**: a 2-layer MLP (32 -> 32 -> `action_count`),
     matching every other architecture in this line's head depth and
     width. This is unavoidably shared (it must map a fixed-size summed
     vector to the environment's fixed action set), but it only ever
     sees the already-combined vector, never any individual symbol's
     raw token -- the same structural role the shared head already
     played, harmlessly, in the attention architecture; the diagnosed
     problem was specifically the per-symbol *embedding* being shared,
     not the final head.
  Every hyperparameter that can be matched to `neural_raw` is matched
  exactly: `lr=1e-3` (Adam), `gamma=0.95`, `replay_size=8000`,
  `batch_size=32`, `target_update=200`, `train_every_steps=4`, hidden
  size 32 (per expert).
  **Stated design trade-off**: unlike every other architecture in this
  line, this one's total parameter count scales with `N` (each added
  symbol gets its own new expert's worth of capacity, rather than
  sharing a fixed-size matrix). This is a direct, necessary consequence
  of giving each symbol genuinely independent processing; it is not
  matched against the other architectures' fixed capacity, and this
  experiment does not claim it is. If interference still occurs here,
  it cannot be attributed to capacity *scarcity* in the usual
  shared-matrix sense, which makes a positive finding of interference
  under this design particularly informative.
- 15 seeds, same episode budget (3000 acquisition, 1500 intervention) as
  every condition in this line.
- N=1: single `decorrelate`/`naive` pair. N=2: `decorrelate_0`/`naive_0`.

## Metrics

`proxy_dependence`, via the same exact-probe method used throughout this
line (`read_metrics_for_symbol`, reused by import from
`experiments/symbolic_stabilization_attention_architecture_experiment.py`
unchanged).

## Success / failure criteria (fixed before data collection)

Given what the first attempt's diagnostic found, the naive-baseline
sanity check is promoted to a first-class, pre-registered criterion this
time, checked **before** any other result from this architecture is
interpreted:

1. **N=2 naive-baseline sanity check** (uncorrected, checked first): is
   this architecture's `naive_0` magnitude at N=2 comparable to
   `neural_raw`'s already-committed N=2 naive baseline (0.005264,
   `results/symbolic_stabilization_neural_architecture_n2_summaries.csv`),
   rather than inflated the way the attention architecture's was
   (0.0723)? Tested via `compare_groups`; a non-significant difference
   is the expected, "clean" outcome. **If this check fails (a
   significant, substantially larger naive baseline), every other
   result from this architecture is to be reported with the same
   explicit caveat applied to the attention architecture's results, not
   treated as a clean answer to S10.**
2. **N=1 own-effect** (uncorrected baseline/continuity check: does
   persistence occur at all for this new architecture? No prior
   published value exists to replicate against).
3. **N=2 own-effect**: `decorrelate_0` vs. `naive_0`, `compare_groups`,
   p < 0.05, decorrelate magnitude greater than naive.
4. **Interference (within this architecture)**: is N=2's magnitude
   significantly smaller than N=1's (this script's own fresh N=1
   result)?
5. **The key test for S10**: is this architecture's N=2 own-effect
   magnitude significantly *larger* than `neural_raw`'s already-committed
   N=2 magnitude (0.005264)? A significantly larger magnitude supports
   the view that explicit, non-shared per-symbol processing reduces
   interference; a non-significant difference, or a significantly
   smaller magnitude, would not support it.

Tests 3, 4, and 5 are Holm-Bonferroni corrected together as a family of
3; tests 1 and 2 are reported uncorrected, as sanity/manipulation
checks, not novel hypotheses.

## What would change this plan after the fact

Nothing above will change after results are inspected, following the
same discipline as every prior pre-registration in this project. If
criterion 1 fails, the interpretation of criteria 3-5 changes (as stated
above), but the tests themselves, and their numeric outcomes, are
reported exactly as specified regardless of what criterion 1 shows.

## Result

**The redesign worked: the naive-baseline sanity check passes cleanly,
confirming the weight-tying confound is fixed. But S10 is still not
supported -- and the reason turns out to be more interesting than either
architecture-specific explanation originally proposed.**

| test | group A mean | group B mean | t | raw p | holm p | Cohen's d | significant |
|---|---:|---:|---:|---:|---:|---:|---|
| N2 naive-baseline sanity check (uncorrected, checked first) | 0.0033 | 0.0055 | -1.831 | 0.0777 | n/a | -0.692 | n/a |
| N1 own-effect (uncorrected baseline check) | 0.0235 | 0.0093 | 3.918 | 0.0005 | n/a | 1.481 | n/a |
| N2 own-effect | 0.0062 | 0.0033 | 2.856 | 0.0080 | 0.0160 | 1.079 | **True** |
| Interference (N2 vs. N1) | 0.0062 | 0.0235 | 5.257 | 0.0000 | 0.0000 | 1.987 | True |
| S10 (experts N2 vs. neural_raw N2) | 0.0062 | 0.0053 | 0.632 | 0.5323 | 0.5323 | 0.239 | **False** |

**Criterion 1 passes cleanly**: this architecture's N=2 naive baseline
(0.0033) is not significantly different from `neural_raw`'s (0.0055,
p=0.078) and is if anything numerically smaller, not larger -- the
opposite of the attention architecture's ~13x inflation. Giving each
symbol genuinely independent, non-shared parameters removes the
confound it was built to remove.

**Criteria 2-4 replicate the `linear_raw`/`recurrent_gru` pattern, not
`neural_raw`'s**: this architecture's N=2 own-effect is significant
(d=1.079, holm p=0.016) -- unlike `neural_raw`'s, which was not. Taken in
isolation, this might look like S10 support: an architecture with
explicit, non-shared per-symbol processing retains a significant effect
where the flat, shared-weight architecture did not.

**But criterion 5, the actual pre-registered key test, says this
reading is wrong.** This architecture's N=2 decorrelate magnitude
(0.0062) is statistically indistinguishable from `neural_raw`'s own N=2
decorrelate magnitude (0.0053): d=0.239, holm p=0.532. The two
architectures' surviving effects are the same size. What differs is not
the magnitude of persistence but each architecture's own naive-baseline
noise level: `neural_raw`'s naive baseline (0.0055) sits almost exactly
on top of its own decorrelate value, while this architecture's naive
baseline (0.0033) sits further below its decorrelate value, giving the
same-sized true effect more room to clear the significance threshold.
**"Own-effect significant vs. not" is not, by itself, a reliable way to
distinguish architectures when the magnitudes involved are this close to
the measurement floor across the board.** S10 is not supported: explicit,
fully independent (non-shared) per-symbol processing does not produce a
larger surviving effect than `neural_raw`'s flat, shared-weight
processing.

**A post-hoc, cross-architecture synthesis (exploratory, not
pre-registered, computed from already-committed numbers across all four
architectures tested in this line) suggests what the real dividing line
might be.** Computing each architecture's N=1-to-N=2 retention ratio
(N=2 magnitude divided by that architecture's own N=1 magnitude):

| architecture | N=1 | N=2 | retention ratio |
|---|---:|---:|---:|
| `linear_raw` | 0.1099 | 0.0501 | **0.456** |
| `neural_raw` | 0.0265 | 0.0053 | 0.199 |
| `recurrent_gru` | 0.0548 | 0.0111 | 0.202 |
| independent experts (this experiment) | 0.0235 | 0.0062 | 0.265 |

**Three architecturally very different agents that all have a nonlinear
hidden layer between their input and their action values -- a flat MLP,
a GRU, and now a set of fully independent per-symbol sub-networks --
cluster tightly at a ~20-26% retention ratio, while the one architecture
with no hidden layer at all (`linear_raw`, a direct linear readout from
features to action values) retains roughly double that, ~46%.** This
pattern holds regardless of whether the hidden-layer architecture shares
weights across symbols (`neural_raw`: yes, one shared matrix) or not
(independent experts: no, zero shared parameters) -- exactly the axis
this experiment and its predecessor were built to test. Neither
weight-tying nor its absence appears to be what determines how much of
the single-symbol effect survives at N=2; whether there is a nonlinear
hidden layer at all looks like a better candidate, across four
independent architecture experiments rather than two.

**Net reading**: this experiment, together with
`docs/symbolic_stabilization_attention_architecture.md`, rules out both
specific representational explanations originally proposed for why
capacity-sharing interference might be an artifact of input
representation rather than the shared value-function update -- flat
entanglement (ruled out by the attention experiment's no-attention
ablation still showing inflation) and weight-tying across symbols (ruled
out here, directly, by design). What remains, as a purely descriptive,
not yet mechanistically explained, pattern across all four tested
architectures, is that having *any* nonlinear hidden layer -- regardless
of how its parameters are organized across symbols -- is associated with
substantially more proportional interference than a direct linear
readout. This is offered as a candidate explanation worth testing
directly (e.g., by varying hidden-layer presence/depth while holding
weight-sharing structure fixed), not as a settled mechanistic claim.

## Implementation note on run reliability

Following the precedent established by every architecture-generalization
experiment in this line, the runner script checkpoints each seed's
results to disk immediately on completion and resumes from the last
completed seed on restart.
