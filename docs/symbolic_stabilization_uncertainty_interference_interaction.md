# Symbolic Stabilization: Does Uncertainty Modulate the Interference Effect? Pre-Registration

Written and committed before any results from this experiment exist.
Direct continuation of `docs/symbolic_stabilization_report.md` Future
Research item 5: "A direct test of whether the interference effect
itself is modulated by outcome uncertainty, combining this report's two
separate lines of investigation" (the reward-noise sweep,
`docs/cue_validity_uncertainty_sweep.md`, and the symbol-count
interference dose-response, `docs/symbolic_stabilization_identity_experiment.md`).

## What this tests

Whether the *size of the interference effect* (the drop in persistence
from N=1 to N=2, both symbols at validity 0.95) is itself different
under high outcome uncertainty (`reward_noise=0.6`) than under no
uncertainty (`reward_noise=0.0`, the condition every other experiment in
this line uses). This is a difference-in-differences question, not a
simple magnitude comparison: three of the four cells needed already
exist in committed results --

- N=1, noise=0.0: 0.1099 (`cue_validity_proxy_dependence_summaries.csv`)
- N=1, noise=0.6: 0.0393 (`cue_validity_uncertainty_sweep_summaries.csv`)
- N=2, noise=0.0: 0.0501 (`symbolic_stabilization_identity_summaries.csv`)
- N=2, noise=0.6: **not yet collected -- the one new condition this experiment runs**

## Design

- Environment: `MultiSymbolCueValidityEnv(cue_validities=[0.95, 0.95], reward_noise=0.6, cue_phase=target_phase=4)`.
- Agent: the same `MultiSymbolLinearAgentWrapper` and hyperparameters as
  every condition in this line, unchanged.
- 15 seeds, same episode budget as every condition in this line.
- Two arms, targeting symbol 0 only: `decorrelate_0` (acquisition with
  both symbols at 0.95 under `reward_noise=0.6`; then
  `env.decorrelate(symbol_id=0)`; continued training, symbol 1 remaining
  valid and `reward_noise` unchanged throughout) and `naive_0` (fresh
  agent, symbol 0 pre-decorrelated, symbol 1 valid, same `reward_noise`,
  from episode 1).

## Metrics

`proxy_dependence` for symbol 0, via the same exact-probe method used
throughout this line.

## Success / failure criteria (fixed before data collection)

1. **Own-effect replication** (uncorrected manipulation check): does
   persistence still occur at all in this combined condition
   (`decorrelate_0` vs. `naive_0`, `compare_groups`, p < 0.05, decorrelate
   magnitude greater than naive)?
2. **N=2 vs. N=1, at noise=0.6** (one Holm-family test, paired with test
   3): is the interference effect (the N1-to-N2 drop) still present under
   high reward noise? Significant, same-direction result expected given
   the effect's robustness at noise=0.0, but tested rather than assumed.
3. **The key test -- difference-in-differences**: is `(N1@noise0 -
   N2@noise0)` different from `(N1@noise0.6 - N2@noise0.6)`? Because all
   four underlying samples are mutually independent (different seeds,
   different conditions, no pairing), this is computed directly as a
   standard two-independent-differences test: each difference's standard
   error is `sqrt(se_a^2 + se_b^2)` from its own two groups' standard
   errors, and the two differences' own difference is tested against the
   combined standard error of both differences, using a normal
   approximation (consistent with this project's existing
   `analysis/stats.py` conventions, extended by this exact formula, not a
   new untested statistical method). No direction is predicted in
   advance: either uncertainty could amplify interference (less reliable
   information makes competition for capacity relatively more costly) or
   dampen it (an already-degraded signal has less room left to lose).

Tests 2 and 3 are Holm-Bonferroni corrected together as a family of 2;
test 1 is reported uncorrected, as pre-specified for manipulation checks
throughout this line.

## What would change this plan after the fact

Nothing above will change after results are inspected, following the same
discipline as every prior pre-registration in this project.

## Result

**Interference survives under high reward noise, and the pre-registered
difference-in-differences test is significant -- but the direction
depends on whether "modulation" is read in absolute or proportional
terms, and both readings are reported rather than picking the more
convenient one.**

| N | noise=0.0 | noise=0.6 |
|---:|---:|---:|
| 1 | 0.1099 | 0.0393 |
| 2 | 0.0501 | 0.0200 |

- **Own-effect / manipulation check**: persistence is still clearly
  present in the combined (N=2, noise=0.6) condition (d=7.48, p<0.0001).
- **Test 2**: interference (N1 > N2) is still present at noise=0.6
  (d=6.19, holm p<0.0001).
- **Test 3, the pre-registered key test**: the absolute interference
  magnitude is significantly smaller at noise=0.6 (0.0192) than at
  noise=0.0 (0.0598) -- a difference-in-differences z=-26.85, holm
  p<0.0001, the most decisive result in this experiment.

**A reading in absolute terms alone would conclude uncertainty
substantially dampens the interference effect.** But this is
confounded with noise's own, already-established effect on the N=1
baseline itself (`docs/cue_validity_uncertainty_sweep.md`: persistence
at N=1 falls from 0.1099 to 0.0393 under noise=0.6, independent of any
second symbol). With less baseline persistence to begin with, there is
mechanically less for a second symbol to take away in absolute terms,
whether or not the underlying *proportional* cost of interference has
actually changed.

**Checking the proportional reading (exploratory, not pre-registered as
a formal test)**: relative shrinkage from N=1 to N=2 is 54.4% at
noise=0.0 and 49.1% at noise=0.6 -- close to each other, substantially
closer than the absolute magnitudes are. Read this way, interference
costs roughly the same *fraction* of whatever persistence exists,
fairly consistently, regardless of outcome uncertainty; the large,
significant absolute difference is substantially explained by noise's
already-known effect on the N=1 baseline, not by a genuinely separate
effect of uncertainty on the interference mechanism itself.

**Net reading**: this experiment does not cleanly resolve "does
uncertainty modulate interference" in either direction. The
pre-registered (absolute) test says yes, decisively; the proportional
reading, offered honestly rather than suppressed because it complicates
the picture, suggests the proportional cost of interference may be
closer to constant across noise levels. Both are reported; neither is
privileged as "the" answer, and a properly pre-registered test of the
*proportional* quantity (not attempted here) would be needed to settle
this more rigorously.
