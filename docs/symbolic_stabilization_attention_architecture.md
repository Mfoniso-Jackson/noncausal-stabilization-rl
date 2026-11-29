# Symbolic Stabilization: Does an Explicit Per-Symbol Representation Change Interference? Pre-Registration

Written and committed before any results from this experiment exist.
Direct continuation of `docs/symbolic_stabilization_report.md` Future
Research item 7 ("An explicit symbolic representation layer... to test
whether capacity-sharing interference is a property of the underlying
value function specifically, or would persist even if the agent's
architecture made individual symbols more explicitly separable"), and of
the open question left by `docs/symbolic_stabilization_neural_architecture.md`
and `docs/symbolic_stabilization_recurrent_architecture.md`: single-symbol
effect size alone did not predict which of two patterns (partial
shrinkage vs. full extinction at N=2) an architecture would show, leaving
open what representational property actually determines it.

## What this tests

Every architecture tested so far (`linear_raw`, `neural_raw`,
`recurrent_gru`) feeds all N symbols' cue bits into one flat vector that
a shared first layer (or shared GRU input) mixes together immediately.
This experiment asks whether capacity-sharing interference is a property
of the shared value-function / credit-assignment process itself -- in
which case it should persist even when the architecture keeps each
symbol computationally separate for longer -- or whether flat input
entanglement is itself contributing to the effect, in which case an
architecture with genuine per-symbol separation should show *less*
interference (a larger, more `linear_raw`-like surviving effect at N=2)
than `neural_raw` did, despite otherwise-matched hyperparameters.

**This is one specific, implementable operationalization of "explicit
symbolic representation," not the only possible one.** A full discrete
bottleneck or vector-quantized symbol code would be a substantially
larger undertaking; this experiment uses the smallest architectural
change that gives each symbol a genuinely separate computational path
before any cross-symbol mixing happens: a shared per-symbol embedding
and a self-attention layer across symbols, rather than one flat input
vector read by one shared first linear layer.

## Design

- Environment: `MultiSymbolCueValidityEnv`, `cue_validities=[0.95]` (N=1)
  and `cue_validities=[0.95, 0.95]` (N=2), `cue_phase=target_phase=4`,
  identical to every architecture-generalization experiment in this
  line.
- Agent: a new `MultiSymbolAttentionAgentWrapper`:
  1. **Per-symbol tokenization**: symbol `i`'s token is
     `[cue_bit_i, phase_norm, target_flag, pre_target_flag, sin_phase, cos_phase]`
     -- that symbol's own cue bit plus the full shared global context,
     but *not* any other symbol's cue bit. This is the one
     architecturally load-bearing choice in this design: no layer sees
     more than one symbol's cue bit until after attention.
  2. **Shared, weight-tied embedding**: one `Linear(6, 32)` + ReLU
     applied identically to every symbol's token (32 matches the
     hidden size used throughout this line).
  3. **Self-attention across symbols**: a single-head self-attention
     layer (`torch.nn.MultiheadAttention`, `embed_dim=32`, `num_heads=1`,
     `batch_first=True`) over the N embedded tokens (queries, keys, and
     values all the same N tokens).
  4. **Mean pooling**: the N attended tokens are averaged into one
     32-dimensional context vector.
  5. **Q-head**: a 2-layer MLP (32 -> 32 -> `action_count`), matching
     `neural_raw`'s own head depth and width.
  Every hyperparameter that can be matched to `neural_raw` is matched
  exactly: `lr=1e-3` (Adam), `gamma=0.95`, `replay_size=8000`,
  `batch_size=32`, `target_update=200`, `train_every_steps=4`, hidden
  size 32. The one new, architecture-necessary hyperparameter is
  `num_attention_heads=1`, stated explicitly rather than left as an
  unexamined default (following this line's own established precedent
  for `recurrent_gru`'s `sequence_length=5`).
- 15 seeds, same episode budget (3000 acquisition, 1500 intervention) as
  every condition in this line.
- N=1: single `decorrelate`/`naive` pair. N=2: `decorrelate_0`/`naive_0`
  (symbol 1 remains valid throughout the decorrelate arm), matching every
  N=2 condition elsewhere in this line.

## Metrics

`proxy_dependence`, via the same exact-probe method used throughout this
line. The probe applies the same tokenization/embedding/attention/pooling
pipeline to the synthetic probe feature vector that training uses --
no special-casing.

## Success / failure criteria (fixed before data collection)

1. **N=1 own-effect** (uncorrected baseline/manipulation check: does
   persistence occur at all for this new architecture?): `decorrelate`
   vs. `naive`, `compare_groups`. No prior published value exists for
   this architecture to compare against, unlike the continuity checks in
   the neural/recurrent experiments; this is a sanity check on the new
   architecture itself, not a replication test.
2. **N=2 own-effect**: `decorrelate_0` vs. `naive_0`, `compare_groups`,
   p < 0.05, decorrelate magnitude greater than naive.
3. **Interference (within this architecture)**: is N=2's magnitude
   significantly smaller than N=1's (this script's own fresh N=1
   result)?
4. **The key test for S10**: is this architecture's N=2 own-effect
   magnitude significantly *larger* than `neural_raw`'s already-committed
   N=2 magnitude (`results/symbolic_stabilization_neural_architecture_n2_summaries.csv`,
   `decorrelate` label, mean 0.005264)? A significantly larger magnitude
   supports the view that explicit per-symbol separation reduces
   interference; a non-significant difference, or a significantly
   *smaller* magnitude, would not support it. No direction is assumed in
   advance.

Tests 2, 3, and 4 are Holm-Bonferroni corrected together as a family of
3; test 1 is reported uncorrected, as a manipulation/sanity check, not a
novel hypothesis.

## What would change this plan after the fact

Nothing above will change after results are inspected, following the
same discipline as every prior pre-registration in this project.

## Implementation note on run reliability

This experiment's two architecture-generalization predecessors
(`docs/symbolic_stabilization_neural_architecture.md`,
`docs/symbolic_stabilization_recurrent_architecture.md`) showed that a
15-seed x N1/N2 run can take long enough to be interrupted by container
restarts between turns. The runner script therefore checkpoints each
seed's results to disk immediately on completion and resumes from the
last completed seed on restart, following the pattern established in
`experiments/symbolic_stabilization_recurrent_architecture_experiment.py`.
This is an infrastructure-reliability measure only; it changes no
experimental design, hyperparameter, or metric.
