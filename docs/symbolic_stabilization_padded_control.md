# Symbolic Stabilization: Padded-Shape Control, Pre-Registration

Written and committed before any results from this experiment exist.
Direct continuation of `docs/symbolic_stabilization_identity_experiment.md`'s
own proposed, not-yet-run disentangling control.

## What this tests

That experiment found persistence magnitude roughly halves when a second,
concurrently-valid symbol is present (0.0501 vs. the single-symbol
baseline's 0.1099), but flagged a genuine alternative explanation it could
not rule out: the two-symbol condition also has one more *action*
(5 vs. 4) than the single-symbol baseline, so the shrinkage might be
generic exploration-dilution across a larger action space rather than
interference from a second genuinely-informative symbol.

This experiment disentangles the two by reusing
`MultiSymbolCueValidityEnv` with `cue_validities = [0.95, 0.0]`: the same
shape (`feature_dim=7`, `action_count=5`) as the real two-symbol
experiment, but the second symbol carries **no information at all**
(validity 0.0 is a genuine Bernoulli(0.5) draw, uncorrelated with
`hidden_state`, not a degenerate constant-zero feature, which would be an
easier, less conservative dummy for the network to learn to ignore). If
the shrinkage reproduces here, with no genuinely informative second
symbol at all, it is an artifact of the larger action/feature shape, not
evidence of multi-symbol interference. If it does not reproduce, that
rules out the shape-alone explanation and strengthens the case for a
genuine multi-symbol effect.

## Design

- Environment: `MultiSymbolCueValidityEnv(cue_validities=[0.95, 0.0], cue_phase=target_phase=4)`.
  Symbol 0 is the real, informative symbol (same validity as every other
  condition in this line); symbol 1 is present, observed, and has its own
  dedicated never-rewarding action, exactly matching the real
  two-symbol experiment's shape, but carries zero predictive information
  throughout -- it is never decorrelated (already uninformative from the
  start) and never separately probed as a target.
- Agent: the same `MultiSymbolLinearAgentWrapper` and hyperparameters as
  `symbolic_stabilization_identity_experiment.py`, unchanged
  (`feature_dim=7`, `action_count=5`, same `lr/gamma/replay/batch/target_update`).
- 15 seeds, same episode budget (3000 acquisition, 1500 intervention) as
  every condition in this line.
- Two arms: `decorrelate_0` (acquisition with symbol 0 at validity 0.95,
  symbol 1 at validity 0.0 throughout; then `env.decorrelate(symbol_id=0)`;
  continued training) and `naive_0` (fresh agent, symbol 0 pre-decorrelated,
  symbol 1 at validity 0.0 from episode 1, trained for the post-intervention
  budget only) -- matching the real two-symbol experiment's `decorrelate_0`/`naive_0`
  construction exactly, with the one deliberate difference being symbol 1's
  validity (0.0 here vs. 0.95 there).

## Metrics

`proxy_dependence` for symbol 0 only (the only symbol with any real
information to measure persistence of), via the same exact-probe method
already used throughout this line.

## Success / failure criteria (fixed before data collection)

Two pre-specified, Holm-Bonferroni-corrected (family of 2) comparisons of
`|final_proxy_dependence|` for symbol 0's `decorrelate_0` arm against:

1. **The real two-symbol experiment's `decorrelate_0` arm** (both symbols
   valid at acquisition, from `results/symbolic_stabilization_identity_summaries.csv`,
   mean 0.0501). If this padded-control's mean is **not significantly
   different** from 0.0501, that supports the shape/exploration-dilution
   explanation: the shrinkage found in the real two-symbol experiment
   would be reproduced by shape alone, with no genuinely informative
   second symbol required.
2. **The single-symbol baseline** (`results/cue_validity_proxy_dependence_summaries.csv`,
   `linear_raw`, `v0.95_decorrelate`, mean 0.1099). If this padded-control's
   mean is **not significantly different** from 0.1099 (and, by
   comparison 1, *is* significantly different from the real two-symbol
   result), that supports the opposite conclusion: padding alone does not
   shrink persistence, and the real two-symbol experiment's shrinkage
   specifically requires a genuinely informative second symbol.

These two outcomes are mutually exclusive and jointly exhaustive of the
two simplest readings; a result that is significantly different from
*both* comparisons (partial shrinkage, neither fully shape-driven nor
fully symbol-driven) is also possible and will be reported as such, not
forced into one of the two clean stories.

A secondary, uncorrected manipulation check: `decorrelate_0` vs. `naive_0`
within this padded condition itself, confirming persistence is still
present at all here (expected, not a success/failure criterion for the
main question).

## What would change this plan after the fact

Nothing above will change after results are inspected, following the same
discipline as every prior pre-registration in this project.

## Result

**Both pre-registered comparisons are significant, so neither of the two
clean stories holds -- but the three numbers decompose precisely into a
small shape effect and a much larger genuine-interference effect.**

| condition | mean \|proxy_dependence\| |
|---|---:|
| single-symbol baseline (no second symbol at all) | 0.1099 |
| padded control (dummy, uninformative second symbol) | 0.0978 |
| two-symbol, both genuinely valid | 0.0501 |

- Padded vs. single-symbol baseline: significantly smaller (d=-4.27,
  holm p<0.0001). Pure action/feature-count padding, with **no**
  genuinely informative second symbol, causes a real but modest
  reduction: 0.1099 to 0.0978, an 11.0% drop.
- Padded vs. two-symbol-both-valid: significantly **larger** (d=26.30,
  holm p<0.0001, the largest effect in this experiment). A genuinely
  informative second symbol causes far more shrinkage than padding alone
  does: 0.0978 to 0.0501, a further 48.8% drop from the padded level.

**Decomposing the original experiment's total shrinkage (0.1099 to
0.0501, a 54.4% drop) by these two numbers**: roughly 20% of it
(0.1099 to 0.0978) is attributable to action/feature-shape dilution
alone, confirmed here with no genuinely informative second symbol
present. The remaining roughly 80% (0.0978 to 0.0501) requires the
second symbol to actually carry predictive information, and cannot be
explained by shape alone.

**Conclusion: the shrinkage found in `docs/symbolic_stabilization_identity_experiment.md`
is substantially, though not purely, a genuine multi-symbol interference
effect.** The honest caveat that experiment raised is resolved, not
dismissed: there is a real, measurable, modest confound from the larger
action space (about one-fifth of the total effect), but it does not come
close to explaining the finding, and the majority of the shrinkage
specifically requires a second, concurrently-valid, genuinely predictive
symbol to be present. This is the first clean evidence in this project
of a phenomenon that is not reducible to single-cue non-causal
stabilization: persistence for one symbol is measurably weakened by the
presence of another, independently-valid symbol competing for the same
agent's learning signal, beyond what the mere existence of an extra
action/feature would predict.

**Limitations of this reading, stated plainly**: this decomposition uses
one specific padding choice (a genuine Bernoulli(0.5) dummy symbol, one
agent class (`linear_raw`-equivalent), one validity level (0.95), and N=2
symbols. Whether the ~20%/~80% split holds at other validity levels,
other symbol counts, or other architectures is not tested here and is not
assumed to generalize.
