# The Advantage-Std Ablation, Repeated at Higher Power

**Status: pre-registered, no data collected yet.**

## Motivation

`docs/symbolic_stabilization_ppo_advantage_std_ablation.md`'s first attempt
(Section 7.38) was inconclusive by its own pre-registered reading rule, not
because the causal question was answered either way, but because one of
its two manipulation checks (`ablation_N3_own_effect`) narrowly missed
Holm correction at 30 seeds (holm p=0.1088) despite being correctly signed
with a real, moderate-to-large effect size (d=0.428) -- the same
"ambiguous specifically because of low power" pattern this project has
resolved the same way every previous time it has occurred (S17->S22,
Section 7.9->Section 7.23/S20). Per `docs/mission_playbook.md` rule 5, the
fix is to rerun it with more seeds, collecting every compared cell fresh
rather than topping up the existing 30.

## What this tests

Identical methodology to the first attempt: both N=1 and N=3 pinned to
the same fixed advantage-normalization divisor (0.2313, unchanged), same
environment, same agent wrapper
(`experiments/symbolic_stabilization_ppo_advantage_std_ablation_experiment.py::FixedStdPPOAgentWrapper`),
same three tests. The only change is sample size: **60 seeds per
condition** (double the original 30), entirely fresh data, fully disjoint
seed base (`82_000_000` for N=1, `83_000_000` for N=3) -- not a reuse or
top-up of Section 7.38's own seeds, matching the precedent set by every
prior higher-powered repeat in this project.

## Primary analysis

Same three pre-registered tests, Holm-corrected as one family, same
labels:

1. `ablation_N1_own_effect`
2. `ablation_N3_own_effect`
3. `ablation_interference_N3_vs_N1`

## Reading rules (fixed in advance, unchanged from the first attempt)

- **Both manipulation checks significant and correctly signed, and
  `ablation_interference_N3_vs_N1` is *not* significant, or significant in
  the shrinking/standard direction**: the advantage-std channel is
  causally necessary -- Section 7.35's mechanism is confirmed causally.
- **Both manipulation checks significant, but `ablation_interference_N3_vs_N1`
  remains significant in the growing direction, comparable in magnitude to
  the unablated N=1-vs-N=3 comparison (d=2.670)**: the advantage-std
  channel is not sufficient on its own -- a genuine falsification of the
  causal reading, reported as such.
- **A result in between**: partial support, with the residual flagged as
  still unexplained.
- **Either manipulation check fails again, even at 60 seeds**: this would
  itself be notable -- not a power problem but a sign that pinning the
  divisor genuinely changes N=3's own training dynamics in some way
  unrelated to the interference question, requiring its own diagnosis
  (e.g. checking whether the pinned value of 0.2313 is simply a poor fit
  for N=3's own update dynamics, independent of the std-channel question)
  before any further attempt at this specific ablation design.

## What this does not test

Same scope limits as the first attempt: this isolates one specific
quantity (the per-batch normalization divisor) at one fixed value shared
by both conditions. It does not test why the raw advantage std is smaller
at higher N in the first place, nor the clipped-surrogate ratio or entropy
bonus.
