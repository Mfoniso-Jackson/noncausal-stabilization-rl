# Symbolic Stabilization: Three-Symbol Padded-Shape Control, Pre-Registration

Written and committed before any results from this experiment exist.
Direct continuation of `docs/symbolic_stabilization_three_symbol_experiment.md`'s
own stated limitation: the N=2-to-N=3 shrinkage (0.0501 to 0.0301) has not
been disentangled from the one-more-action shape confound the way the
N=1-to-N=2 step was in `docs/symbolic_stabilization_padded_control.md`
(found there: ~20% shape, ~80% genuine interference).

## What this tests

`cue_validities=[0.95, 0.95, 0.0]`: symbols 0 and 1 genuinely valid,
symbol 2 a genuine Bernoulli(0.5) dummy carrying no information, at the
same shape (`feature_dim=8`, `action_count=6`) as the true three-symbol
experiment. Decorrelate symbol 0 only (symbols 1 stays valid, symbol 2
stays uninformative throughout, exactly as it already was). This isolates
the N=2-to-N=3 shape step (same two informative symbols, one more
dummy action/feature) from the N=2-to-N=3 interference step (a third
*genuinely informative* symbol added).

## Design

- Environment: `MultiSymbolCueValidityEnv(cue_validities=[0.95, 0.95, 0.0], cue_phase=target_phase=4)`.
- Agent: the same `MultiSymbolLinearAgentWrapper` and hyperparameters as
  every condition in this line, unchanged.
- 15 seeds, same episode budget (3000 acquisition, 1500 intervention).
- Two arms, targeting symbol 0 only (symbol 2 is never decorrelated; it
  is already uninformative from the start): `decorrelate_0` (acquisition
  with symbols 0 and 1 at validity 0.95, symbol 2 at validity 0.0
  throughout; then `env.decorrelate(symbol_id=0)`; continued training)
  and `naive_0` (fresh agent, symbol 0 pre-decorrelated, symbol 1 valid
  and symbol 2 uninformative from episode 1, post-intervention budget
  only).

## Metrics

`proxy_dependence` for symbol 0, via the same exact-probe method used
throughout this line.

## Success / failure criteria (fixed before data collection)

Three pre-specified, Holm-Bonferroni-corrected (family of 3) comparisons
of this padded condition's `decorrelate_0` `|final_proxy_dependence|`
against:

1. **True N=3** (`results/symbolic_stabilization_three_symbol_summaries.csv`,
   `decorrelate_0`, symbol 0, mean 0.0301). If **not significantly
   different**, the full N=2-to-N=3 drop is shape-driven, with no need
   for the third symbol to be genuinely informative. If **significantly
   larger** (closer to N=2), that shows genuine third-symbol interference
   is doing real work beyond shape.
2. **True N=2** (`results/symbolic_stabilization_identity_summaries.csv`,
   `decorrelate_0`, mean 0.0501). If **not significantly different**,
   shape alone (going from N=2's shape to N=3's shape, holding
   informative-symbol-count at 2) causes none of the further shrinkage.
   If **significantly smaller**, some shape-driven shrinkage occurs even
   with no third informative symbol added.
3. **Single-symbol baseline, N=1** (`results/cue_validity_proxy_dependence_summaries.csv`,
   `linear_raw`, `v0.95_decorrelate`, mean 0.1099), for completeness of
   the full comparison chain.

A secondary, uncorrected manipulation check: `decorrelate_0` vs. this
condition's own `naive_0`, confirming persistence is still present here
at all.

## What would change this plan after the fact

Nothing above will change after results are inspected, following the same
discipline as every prior pre-registration in this project.

## Result

**All three pre-registered comparisons are significant, so the padded
condition sits strictly between every pair of reference points -- a
clean, fully decomposable three-way ordering.**

| condition | mean \|proxy_dependence\| |
|---|---:|
| N=1 (single symbol) | 0.1099 |
| N=2 (true, both valid) | 0.0501 |
| N=3 padded (2 valid + 1 dummy) | 0.0444 |
| N=3 (true, all 3 valid) | 0.0301 |

- Padded vs. true N=2: significantly smaller (d=-3.15, holm p<0.0001).
  Adding one more dummy action/feature (no new information) to the N=2
  condition causes a real, modest further drop: 0.0501 to 0.0444, an
  11.4% decrease.
- Padded vs. true N=3: significantly larger (d=6.59, holm p<0.0001).
  Making the third symbol genuinely informative, rather than a dummy,
  causes much more shrinkage than the shape change alone: 0.0444 to
  0.0301, a further 32.2% decrease.

**Decomposing the N=2-to-N=3 step (0.0501 to 0.0301, a 39.9% total drop)**:
of the total 0.0200 drop, 0.0057 (about 28.5%) is attributable to the
shape change alone (one more action/feature, no new information), and
the remaining 0.0143 (about 71.5%) requires the third symbol to actually
carry predictive information.

**This closely replicates the N=1-to-N=2 step's own decomposition**
(`docs/symbolic_stabilization_padded_control.md`: ~20% shape, ~80%
genuine interference) with a similar, though not identical, split
(~28.5% shape, ~71.5% interference here). Two independent steps of the
dose-response curve, decomposed the same way, both landing in the same
rough range (a modest but real shape contribution, a substantially
larger genuine-interference contribution), is further evidence that the
overall phenomenon -- persistence shrinking as more concurrently-valid
symbols compete for one network's capacity -- is real and not an artifact
of the growing action space alone, now confirmed at two separate steps
rather than one.
