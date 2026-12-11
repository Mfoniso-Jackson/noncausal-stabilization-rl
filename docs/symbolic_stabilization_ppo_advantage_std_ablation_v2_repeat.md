# The Narrower Advantage-Std Ablation, Repeated at Higher Power

**Status: pre-registered, no data collected yet.**

## Motivation

Section 7.40's intervention-phase-only design restored `ablation_N1_own_effect`
to significance, confirming Section 7.39's whole-run design was the
confound, not the underlying causal question. But `ablation_N3_own_effect`
narrowly missed correction (holm p=0.0723, d=0.481) with a consistent,
correctly-signed, moderate effect size -- unlike Section 7.39's own
higher-powered repeat, where the effect size *shrank* with more seeds
(the signature of a structural confound), this pattern (a stable,
moderate, correctly-signed effect that simply hasn't cleared the
threshold at n=30) is the project's standard "ambiguous specifically
because of low power" case (mission playbook rule 5), resolved the same
way every previous time: rerun every compared cell fresh at a higher
seed count.

## What this tests

Identical methodology to Section 7.40 (the intervention-phase-only
design, same `FIXED_ADV_STD=0.2313`, same
`InterventionOnlyFixedStdWrapper`). **60 seeds per condition** (double
Section 7.40's 30), entirely fresh data, fully disjoint seed base
(`86_000_000` for N=1, `87_000_000` for N=3).

## Primary analysis

Same three pre-registered tests, Holm-corrected as one family:

1. `ablation_N1_own_effect`
2. `ablation_N3_own_effect`
3. `ablation_interference_N3_vs_N1`

## Reading rules (fixed in advance, unchanged from Section 7.40)

- **Both manipulation checks significant and correctly signed, and
  `ablation_interference_N3_vs_N1` is *not* significant, or significant in
  the shrinking/standard direction**: the advantage-std channel, isolated
  to the intervention phase, is causally necessary -- Section 7.35's
  mechanism is confirmed causally.
- **Both manipulation checks significant, but `ablation_interference_N3_vs_N1`
  remains significant in the growing direction, comparable in magnitude to
  the unablated N=1-vs-N=3 comparison (d=2.670)**: a genuine falsification
  of the causal reading, reported as such.
- **A result in between**: partial support, residual flagged as
  unexplained.
- **`ablation_N3_own_effect`'s effect size shrinks relative to Section
  7.40's 0.481 (the shrinking-with-more-seeds signature of a structural
  confound, as in Section 7.39)**: this specific design is retired, same
  as the whole-run design was, rather than attempted a fourth time.
- **`ablation_N3_own_effect` still fails to reach significance but the
  effect size holds steady or grows**: a genuine, still-underpowered
  effect; report honestly as inconclusive rather than escalating seed
  count indefinitely, and flag the question as needing a different
  approach (e.g. a paired/within-seed design) rather than more seeds.

## What this does not test

Same scope limits as Section 7.40.
