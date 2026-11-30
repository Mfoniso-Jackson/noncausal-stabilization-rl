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

## Result

**S10 is not supported, and not because interference generalizes
cleanly to this architecture -- because this specific operationalization
of "explicit symbolic representation" has its own confound, surfaced
and reported in full rather than smoothed over.**

| test | group A mean | group B mean | t | raw p | holm p | Cohen's d | significant |
|---|---:|---:|---:|---:|---:|---:|---|
| N1 own-effect (uncorrected baseline check) | 0.0205 | 0.0090 | 2.749 | 0.0104 | n/a | 1.039 | n/a |
| N2 own-effect | 0.0753 | 0.0723 | 0.910 | 0.3706 | 0.3706 | 0.344 | **False** |
| Interference (N2 vs. N1) | 0.0753 | 0.0205 | -12.802 | 0.0000 | 0.0000 | -4.839 | True, but **backwards** |
| S10 (attention N2 vs. neural_raw N2) | 0.0753 | 0.0053 | 31.525 | 0.0000 | 0.0000 | 11.915 | True (literal) |

Taken at face value, two of these four results look dramatic: a
highly significant "interference" comparison and a highly significant
S10 comparison, both suggesting this architecture preserves far more
persistence than `neural_raw` did. **Both readings are wrong, and the
pre-registered N2 own-effect test is what reveals why.**

**The N=2 own-effect is not significant (p=0.37): the decorrelate arm
(0.0753) is statistically indistinguishable from this architecture's own
naive arm (0.0723) at N=2.** A naive agent, by construction, never
acquires any association with the pre-decorrelated symbol -- it should
show a `proxy_dependence` near the measurement floor, as every other
architecture's N=2 naive control does (`neural_raw`: 0.0055;
`recurrent_gru`: 0.0056; this architecture's own N=1 naive: 0.0090, all
close to zero). This architecture's N=2 naive control (0.0723) is
roughly **13x larger** than `neural_raw`'s and comparable in magnitude to
its own decorrelate arm. That is not what a genuine, learned,
decorrelation-surviving persistence effect looks like; it is the
signature of the *metric itself* responding to architecture structure
independent of any association ever being learned.

**Diagnosing where the inflation comes from (exploratory, not
pre-registered): it appears exactly where real multi-token attention
computation begins, not before.** At N=1, self-attention over a single
token is degenerate -- softmax over one key is always 1, so the
attention layer is a pure pass-through and the architecture reduces to
embed -> pool -> head, structurally close to a flat net. Consistent with
this, N=1's naive baseline (0.0090) matches `neural_raw`'s N=1 naive
(0.0085) almost exactly: no inflation. At N=2, attention is no longer
degenerate -- two tokens, identical in every feature except one scalar
cue bit, now interact through a real softmax-weighted combination before
mean pooling. The inflation appears exactly here. The most direct
reading is that this architecture's own-effect test fails to show
learned persistence at N=2 not because interference was defeated, but
because the attention-and-pool pipeline over near-duplicate multi-symbol
tokens is itself sensitive to a token's own cue bit in a way this
training budget does not suppress, inflating `proxy_dependence` for
*both* arms roughly equally and swamping any genuine, smaller,
decorrelation-related signal that might be underneath it.

**The literal, pre-registered S10 test (criterion 4) is significant and
in the predicted direction, but this verdict should not be read as
"explicit symbolic representation reduces interference."** It compares
raw decorrelate magnitudes across architectures without controlling for
each architecture's own naive baseline, which was a safe simplification
when every other architecture's naive baseline was uniformly close to
zero (true for `linear_raw`, `neural_raw`, `recurrent_gru`) but breaks
down here because this architecture's own naive baseline is itself
inflated by roughly the same amount. Reporting S10 as "supported" on
this literal test alone, without the own-effect result and the
naive-baseline comparison that explains it, would misrepresent what
actually happened.

**The "interference" comparison (criterion 3) is significant but in the
opposite direction from every other architecture tested in this
research line: N=2's magnitude (0.0753) is more than three times larger
than N=1's (0.0205), not smaller.** This is not evidence of weaker
interference; combined with the own-effect null result, it is better
read as further evidence that N=2's elevated magnitude is substantially
driven by the architecture-specific inflation described above, not by a
genuine, more-persistent, learned effect.

**Net reading: this experiment does not answer the question it set out
to ask, because the specific architecture built to ask it introduced a
confound of its own.** Whether capacity-sharing interference is a
property of the shared value-function update or partly an artifact of
flat input entanglement remains open. What this experiment does
establish is that giving an architecture explicit per-symbol tokens and
combining them via attention is not a free way to test that question --
the combination mechanism itself can introduce exactly the kind of
representation-dependent measurement artifact this whole research line
has worked to rule out in every other case (the padded-shape controls,
the CDS structural limitation). This is reported in full, as a negative
and partially inconclusive result, rather than read selectively for the
one test that came out "significant in the right direction."

## Diagnostic addendum: what actually causes the N=2 naive-baseline inflation

Written after the Result section above, following a direct request to
diagnose the artifact before attempting any architectural redesign.
**This overturns the mechanistic hypothesis offered in the Result
section above (that self-attention's cross-token softmax mixing was
responsible). It was not.** Two cheap, targeted checks
(`analysis/diagnose_attention_architecture_artifact.py`, exploratory,
not pre-registered -- diagnosing an already-observed anomaly, not
testing a new hypothesis fixed in advance):

1. **Is the inflation present at initialization (zero training), or does
   it emerge during training?** Fifteen freshly-initialized agents (no
   training at all) were probed directly at N=1 and N=2. Both are small
   and comparable (N=1: 0.0018, N=2: 0.0008) -- **no inflation at
   initialization.** The already-committed trained naive arm's value
   (0.0723) is reached only after training: trained vs. untrained,
   t=26.741, p<0.0001, d=10.107. The inflation is a training-time
   effect, not an architectural sensitivity baked in at random init.
2. **Is self-attention's cross-token mixing specifically responsible?**
   A no-attention ablation (`NoAttentionQNet`: identical shared
   per-symbol embedding and mean-pooling, head unchanged, the
   self-attention layer simply removed) was trained on the exact same
   naive-arm condition (symbol 0 decorrelated from episode 1, symbol 1
   valid throughout, N=2, 15 seeds). **Result: the inflation is
   unchanged.** No-attention trained naive (0.0735) is statistically
   indistinguishable from the real attention architecture's trained
   naive (0.0723): t=-0.330, p=0.744, d=-0.125. Removing self-attention
   entirely does not fix it.

**The actual mechanism: a shared, weight-tied per-symbol embedding
generalizes cue-sensitivity across symbols, including to symbols that
were never predictive.** Both architectures apply the *same* embedding
weights to every symbol's token. Because symbol 1 is genuinely valid
throughout the naive arm, training pushes that shared embedding function
to become sensitive to its token's own cue-bit feature in order to
extract symbol 1's real predictive value. But since the weights are
tied, not independent per symbol, that same learned sensitivity applies
identically when the embedding processes symbol 0's token -- even though
symbol 0's bit carried zero information for the entire training run.
Mean-pooling then carries this spurious, symbol-0-directed sensitivity
into the final Q-values, which the probe (which perturbs only symbol
0's bit) picks up as a large, illusory `proxy_dependence`. This is not
an attention-specific problem; it is a direct, if unintended,
consequence of the specific design choice this experiment used to
operationalize "explicit per-symbol representation" cheaply --
weight-tying the embedding across symbols, which turns out to *create* a
new, different form of cross-symbol interference (via representation
sharing) rather than avoiding the one this research line already
established (via value-function/credit-assignment sharing).

**This has a direct, actionable implication for any future attempt at
this question.** An architecture meant to test whether explicit
per-symbol separation reduces capacity-sharing interference should not
weight-tie its per-symbol processing across symbols -- doing so
reintroduces a representation-level sharing mechanism that can itself
produce exactly the kind of cross-symbol sensitivity the experiment was
built to rule out as a cause. A cleaner design would give each symbol
genuinely independent (non-shared) parameters for at least the first
stage of processing, combining them only at a later, more explicit
stage (e.g., independent per-symbol sub-networks producing candidate
values, combined by a small, separately-parameterized gate), so that
training on one symbol's validity cannot directly alter the weights used
to process a different symbol's input.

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
