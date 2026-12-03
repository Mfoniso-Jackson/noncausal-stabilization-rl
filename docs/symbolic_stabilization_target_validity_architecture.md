# Symbolic Stabilization: Does the Target Symbol's Own Validity Change Interference Magnitude? Testing S19, Pre-Registration

Written and committed before any results from this experiment exist.
Direct continuation of `docs/symbolic_stabilization_report.md` Future
Research item 4. Section 7.8 (`docs/symbolic_stabilization_asymmetric_validity.md`)
already asked whether interference depends on the *companion* symbol's
own validity (yes, continuously) while holding the target fixed at
0.95. Every experiment in this report that varies symbol count holds
the *target* symbol's own validity fixed at 0.95 throughout. This
experiment asks the complementary question: does the target symbol's
own validity change how much of its single-symbol persistence survives
when a second, concurrently-valid symbol is present?

## What this tests

Hypothesis S19: the target symbol's own validity level changes the
magnitude of the capacity-sharing interference effect (operationalized
as the N1-to-N2 absolute drop, and descriptively as the retention
ratio) -- tested by comparing the drop at target validity 0.5 against
the already-established drop at target validity 0.95, with the
companion symbol held fixed at validity 0.95 in both cases (the
standard companion validity used throughout this report's N=2
experiments, e.g. Section 7.2).

Validity 0.5 is chosen as the new condition because it is already
established, at N=1, in the companion report (`docs/research_report.md`,
`linear_raw`, mean final `|proxy_dependence|` = 0.0619, label
`v0.5_decorrelate`, `results/cue_validity_proxy_dependence_summaries.csv`)
-- reused directly rather than rerun, following this report's standing
practice of reusing already-committed baselines wherever the exact same
condition was already run.

## Design

- Environment: `MultiSymbolCueValidityEnv(cue_validities=[0.5, 0.95], cue_phase=target_phase=4)`
  -- target symbol 0 at validity 0.5 (the new condition), companion
  symbol 1 fixed at 0.95 (matching every other N=2 experiment's
  companion validity in this report).
- Agent: `MultiSymbolLinearAgentWrapper`, identical hyperparameters to
  every condition in this line.
- 15 seeds, same episode budget (3000 acquisition, 1500 intervention) as
  every condition in this line.
- Two arms: `decorrelate_0` (target symbol decorrelated after
  acquisition) and `naive_0` (target symbol pre-decorrelated for the
  full intervention budget).
- **Reused, not rerun**: N=1 at validity 0.5 (`cue_validity_proxy_dependence_summaries.csv`,
  `linear_raw`, `v0.5_decorrelate`/`v0.5_naive`); N=1 and N=2 at target
  validity 0.95 (`cue_validity_proxy_dependence_summaries.csv`
  `v0.95_decorrelate` and `results/symbolic_stabilization_identity_summaries.csv`
  `decorrelate_0`, respectively, both already established in Sections
  7.2 and elsewhere).

## Metrics

`proxy_dependence` for the target symbol (symbol 0), via the same
exact-probe method used throughout this line.

## Success / failure criteria (fixed before data collection)

**Primary family (2 tests, Holm-Bonferroni corrected together):**

1. **Own-effect at N=2, target validity 0.5** (`decorrelate_0` vs.
   `naive_0`): confirms a real, measurable effect exists at this new
   validity level before testing whether interference on it differs
   from the validity-0.95 case.
2. **S19_DiD**: difference-in-differences between the N1-to-N2 drop at
   target validity 0.5 (new N2 data vs. reused N1 data) and the N1-to-N2
   drop at target validity 0.95 (both already established,
   `docs/symbolic_stabilization_identity_experiment.md`). A significant
   result means the target's own validity changes the *absolute*
   magnitude of interference; a non-significant result means the drop
   is statistically indistinguishable in absolute terms across the two
   validity levels tested (not the same claim as the retention *ratio*
   being identical, reported descriptively alongside).

**Secondary (uncorrected, descriptive):**

3. Naive-baseline sanity check: this condition's N=2 naive-arm magnitude
   against the already-established validity-0.95 N=2 naive-arm
   magnitude (guards against a repeat of the attention-architecture
   inflation confound).

## What would change this plan after the fact

Nothing above will change after results are inspected, following the
same discipline as every prior pre-registration in this project.

## Result

**Both pre-registered tests reach a fully-powered, Holm-Bonferroni-surviving verdict. S19 is supported: the target symbol's own validity changes interference magnitude, and the direction is informative.**

| target validity | N1 | N2 | retention ratio |
|---:|---:|---:|---:|
| 0.5 | 0.0619 | 0.0214 | 34.5% |
| 0.95 | 0.1099 | 0.0501 | 45.6% |

- **N2_v0.5_own_effect**: a real, strongly significant effect exists at
  target validity 0.5 (0.0214 vs. 0.0035, d=7.20, holm p<0.0001) --
  interference does not eliminate the effect at this validity, so the
  interference question is meaningfully assessable here.
- **S19_DiD_v0.5_vs_v0.95**: the absolute N1-to-N2 drop differs
  significantly between the two target-validity levels (z=14.07, holm
  p<0.0001).
- Naive-baseline sanity check: clean (0.0035 vs. 0.0035, identical to
  four decimal places) -- no inflation confound at this validity level.

**Reading**: a target symbol that is itself less valid (0.5) retains a
*smaller* proportion of its own single-symbol persistence under
competition (34.5%) than a highly-valid target (0.95, 45.6%) --
interference is proportionally worse, not better, for a weaker target.
This is a new, informative axis distinct from Section 7.8's finding
(which varied the *companion's* validity and found continuous scaling
of interference with how informative the competitor is). Together, the
two results describe different sensitivities: how much a symbol's own
persistence survives depends on how informative *that symbol itself*
is, not only on how informative the *thing competing with it* is.
Taken at face value, a less-valid target has proportionally less
"capacity claim" of its own to defend once a second symbol starts
competing for the same representational resource -- though this
experiment tests only two validity levels and does not establish
whether the relationship is monotonic, linear, or itself a further
dose-response across more values.
