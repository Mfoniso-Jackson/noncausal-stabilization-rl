# Symbolic Stabilization in Reinforcement Learning: Multi-Symbol Interference in Persistent Non-Causal Dependence

*Technical research report. All results below are drawn directly from this repository's committed `results/*.csv` and `reports/*.md` files, each produced by a pre-registered experiment script (design, metrics, and success criteria committed to `docs/` before data collection). No result in this report was generated for it; every number is traceable to a specific experiment and can be reproduced by running the corresponding `experiments/*.py` script. This report is a companion to, and builds directly on, `docs/research_report.md` ("Non-Causal Stabilization in Reinforcement Learning"), reusing its environment family, metrics, and statistical conventions without modification unless stated.*

## Abstract

A companion project (`docs/research_report.md`) established that reinforcement learning agents under function approximation develop persistent, intervention-surviving dependence on a single predictive-but-non-causal cue, graded by representation, capacity, and coordinate accessibility. This report asks a question that single-cue environment cannot pose at all: when more than one predictive symbol is present at once, each independently valid, does persistence on one symbol depend on anything beyond that symbol's own validity? We build `MultiSymbolCueValidityEnv`, extending the companion project's environment to `N` independently-valid, independently-intervenable symbolic cues sharing one causal mechanism, and find a clean, three-point, monotonic dose-response: mean persistence magnitude for a decorrelated symbol falls from 0.110 (no competing symbol) to 0.050 (one other valid symbol present) to 0.030 (two other valid symbols present), both steps statistically decisive (Cohen's d of −23.8 and −11.5 respectively) and symmetric across symbol identity (ruling out an implementation artifact). Because adding symbols also adds actions, we built a padded-shape control at each step — a same-shape condition where the additional symbol(s) are genuine, variance-preserving dummies carrying no information — and found both steps are substantially, though not purely, driven by genuine interference between concurrently-valid symbols rather than the larger action space alone: roughly 20–29% of each step's shrinkage is attributable to shape, and the remaining 71–80% requires the competing symbol to actually be informative. We also report the first valid test, in this project's history, of whether environmental outcome uncertainty increases non-causal persistence (it does not; persistence decreases monotonically with added reward-delivery noise while remaining significant at every level tested), after finding and documenting that a pre-existing, unrelated experimental pipeline could not have tested this validly because it tied agent hyperparameters directly to the uncertainty label. Every reused metric, agent, and control is unmodified from the companion project; the only genuinely new capability is per-symbol intervention, confirmed to work with zero changes to the existing metric functions.

## 1. Introduction

`docs/research_report.md` treats non-causal stabilization as a single-cue phenomenon: one predictive signal, one hidden state, one intervention. That scope was deliberate and is not revisited here. But the research question motivating this entire project was broader from the outset: whether learning systems develop, stabilize, and revise *symbolic* heuristics — associations with discrete, identifiable cues — under conditions closer to how such cues actually arise, in the presence of other concurrently-available, independently-reliable predictors. A single-cue environment cannot even pose this question: there is nothing for one symbol's persistence to interact with. This report builds the minimum environment capable of posing it, and reports what happens.

## 2. Research Motivation

The practical motivation mirrors the companion project's (`docs/research_report.md` Section 2): behavioural robustness of adaptive systems under distribution shift. But multi-symbol environments are the more realistic case. Real predictive signals rarely arrive alone; an agent (biological or artificial) that must decide how much to rely on an invalidated cue typically does so while other, still-valid signals remain available. Whether persistence on one cue is affected by the presence of others bears directly on how robustness evaluation should be scoped: a single-cue test, however rigorous, may systematically over- or under-estimate real-world persistence if cue competition changes the picture.

## 3. Related Work

*As in the companion report, citations here were checked via live web search for bibliographic accuracy; this section reuses two citations already verified in `docs/research_report.md` (Rescorla & Wagner, 1972; Mackintosh, 1975) in a different role, and adds one newly-verified citation specific to this report's finding.*

The companion report already identifies the Rescorla-Wagner model (Rescorla & Wagner, 1972) as the closest theoretical match to the gradient-asymmetry mechanism behind reversal-faster-than-decorrelation (its Section 7.3/H3). That same model's signature, most-cited prediction is directly relevant here rather than there: **cue competition**. Because the Rescorla-Wagner update rule distributes a single, shared prediction-error term across every cue present on a given trial, a cue trained together with an equally or more predictive second cue accrues *less* associative strength than the same cue trained alone — the phenomena known as **blocking** and **overshadowing**, with blocking's classic demonstration due to Kamin (1969). This report's central finding (persistence on one symbol shrinks when a second, independently-valid symbol is concurrently present, and shrinks further with a third) is the behavioural-persistence analogue of exactly this prediction: a shared-capacity account, now demonstrated in a reinforcement-learning agent's Q-value-based policy rather than in classical-conditioning associative strength. We do not claim the mechanism is identical (Rescorla-Wagner is a trial-level associative-strength update; our agents are Q-learning-style value-function approximators trained over thousands of episodes), only that the qualitative prediction — concurrently-present predictors compete for a shared, limited capacity to acquire persistent influence — transfers.

Mackintosh (1975) and Pearce and Hall (1980), already discussed in the companion report for their opposite predictions about how a cue's own associability changes with its own predictive reliability, are relevant here in a different way: both models are explicitly built to handle *multiple concurrent cues*, and both predict that attention (and hence future learning) allocated to one cue depends on the presence and relative validity of others, not just on that cue's own validity in isolation — the same qualitative structure this report's dose-response demonstrates empirically, independent of which of the two accounts (if either) best describes the trial-by-trial mechanism.

## 4. Formal Problem Definition

### 4.1 Environment family

`env/multi_symbol_cue_validity_env.py::MultiSymbolCueValidityEnv` generalizes `CueValidityEnv` (companion report Section 4.1) to `N ≥ 1` independent symbolic cues sharing one hidden state. One shared hidden state `h ∈ {0,1}`, sampled i.i.d. Bernoulli(0.5), is never observed. Each symbol `i` has its own validity `v_i`, its own per-episode Bernoulli draw via the same `validity_to_probs` formula as the single-cue environment, and its own dedicated, never-rewarding action. One causal action yields reward `+1` iff `h=1` (subject to an optional `reward_noise` parameter, reused unchanged from the single-cue environment: with that probability, a correctly-earned reward is withheld). `decorrelate(symbol_id)` and `reverse(symbol_id)` intervene on exactly one symbol, leaving every other symbol's validity and intervention state untouched (`symbol_id=None` intervenes on all symbols at once, recovering the single-cue environment's behaviour as the `N=1` case). This per-symbol intervention is the one genuinely new environment capability this report required; built as a separate class from `CueValidityEnv` so none of the companion report's dozens of experiments carry any regression risk.

### 4.2 Metric reuse

`metrics/cue_validity.py::proxy_dependence` and `cue_dependence_score` are used completely unmodified. Both take explicit action arguments with no assumption about total action count; probing symbol `i`'s own effect means calling them once with `cue_action = cue_action(i)` and every other action (every other symbol's cue action, plus two neutral actions) folded into `neutral_actions` for that specific probe — confirmed directly with a hand-built Q-function test (`tests/multi_symbol_cue_validity_env_test.py`), not merely asserted.

### 4.3 Falsifiable hypotheses

| ID | Hypothesis |
|---|---|
| S1 | Environmental outcome uncertainty increases non-causal persistence. |
| S2 | Persistence on one symbol survives when one or more other, concurrently-valid symbols are present. |
| S3 | Persistence magnitude for one symbol depends on the number of other concurrently-valid symbols present, beyond what that symbol's own validity alone predicts. |
| S4 | The effect in S3 is symmetric across symbol identity (not an artifact of which specific symbol/action index is examined). |
| S5 | The effect in S3 is attributable, at least in part, to the larger action/feature space itself (shape), not solely to genuine interference between informative symbols. |

## 5. Experimental Methodology

Identical conventions to the companion report (`docs/research_report.md` Section 5): every experiment pre-registered in `docs/*.md` before data collection; naive controls (fresh agent, same post-intervention budget) and, where applicable, floor controls; Holm-Bonferroni correction within each experiment's own pre-registered family; 15 seeds per condition, matching the companion report's established convention for this effect-size scale. Agent: `agents/dqn_agent.py::DQNAgent`, parameterized for each environment's `feature_dim`/`action_count` (identical algorithm to the companion report's `linear_raw`, same hyperparameters — `lr=0.015, gamma=0.95, replay_size=8000, batch_size=32, target_update=50, train_frequency=4` — carried over unchanged in every experiment below). Episode budget identical throughout: 3000 acquisition episodes (annealed epsilon 1.0→0.04), 1500 post-intervention episodes (fixed epsilon 0.04).

## 6. Metric Definitions

Identical to the companion report (Section 6): `proxy_dependence` (primary), `cue_dependence_score` (secondary), both reused without modification (Section 4.2). No new metric was introduced for this report.

## 7. Experimental Results

### 7.1 Uncertainty: the first valid test of S1 (`docs/cue_validity_uncertainty_sweep.md`)

Before any multi-symbol work, we found that a pre-existing, unrelated experimental pipeline (`experiments/run_pipeline.py`, predating this project's own work) could not validly test S1 at all: it set the agent's exploration bias and weight regularization as a direct function of its own "uncertainty" label, mechanically forcing more cue-directed behaviour at higher nominal uncertainty by construction (full diagnosis in `docs/symbolic_stabilization_audit.md` Section 2). We built the first valid test instead: `reward_noise ∈ {0.0, 0.3, 0.6}` (an environment property only, never read by or passed to the agent) crossed with `cue_validity ∈ {0.0, 0.95}`, `linear_raw`, 15 seeds, on the single-cue `CueValidityEnv`. **Result: S1 is not supported, and the data point the opposite direction.** At `v=0.95`, Cohen's d falls monotonically as noise increases — 23.59 (noise=0.0) → 16.24 (noise=0.3) → 11.88 (noise=0.6) — all three levels remaining highly significant after correction (adjusted p<0.0001 throughout), so persistence is not eliminated by uncertainty, but its magnitude shrinks rather than grows. The floor control (`v=0.0`) remains clean at every noise level (|d|<0.3, none significant), ruling out a noise-variance measurement artifact.

### 7.2 N=2: persistence survives, but its magnitude is not explained by validity alone (`docs/symbolic_stabilization_identity_experiment.md`)

Two symbols, both at validity 0.95 during acquisition; one decorrelated, the other remaining valid throughout. `linear_raw`-equivalent agent (`feature_dim=7`, `action_count=5`), 15 seeds. **S2 supported**: both symbols show large, significant own-effects (decorrelate vs. naive: d=18.79 symbol 0, d=16.38 symbol 1, both holm p<0.0001). **S3 supported**: the decorrelated symbol's magnitude (0.0501) is significantly smaller than the already-established single-symbol baseline (0.1099, d=−23.79, holm p<0.0001) — the largest effect in this experiment. **S4 supported**: symbols 0 and 1 are statistically indistinguishable (d=0.13, p=0.74), confirming the shrinkage is not identity-specific.

### 7.3 N=2 padded-shape control: disentangling S3 from S5 (`docs/symbolic_stabilization_padded_control.md`)

The N=2 result leaves open whether the shrinkage is genuine symbol interference or simply reflects the larger action space (5 actions vs. 4) diluting exploration. We reran with `cue_validities=[0.95, 0.0]`: the same shape, but the second symbol is a genuine Bernoulli(0.5) dummy carrying no information. **Result: both comparisons are significant, decomposing the effect precisely.** Padded mean 0.0978 is significantly larger than the true two-symbol result (0.0501, d=26.30, holm p<0.0001) and significantly smaller than the single-symbol baseline (0.1099, d=−4.27, holm p<0.0001). Of the total 54.4% shrinkage from N=1 to true N=2, roughly 20% (0.1099→0.0978) is attributable to shape alone; the remaining roughly 80% (0.0978→0.0501) requires the second symbol to actually carry information. **S5 is supported, but only partially**: a real, modest shape contribution exists alongside a substantially larger genuine-interference contribution.

### 7.4 N=3: the dose-response continues (`docs/symbolic_stabilization_three_symbol_experiment.md`)

Three symbols, all at validity 0.95; one decorrelated at a time, in turn, the other two remaining valid throughout (`feature_dim=8`, `action_count=6`). **S2 supported** for all three symbols (own-effects: d=15.74, 14.99, 12.94, all p<0.0001). **S3 supported, continuing as a dose-response rather than a one-off step**: the decorrelated symbol's magnitude (0.0301) is significantly smaller than both the N=2 result (0.0501, d=−11.45, holm p<0.0001) and the N=1 baseline (0.1099, d=−28.75, holm p<0.0001, the largest effect in this experiment). **S4 supported**: all three pairwise symbol comparisons are non-significant after correction (holm p=0.478, 0.076, 0.107).

![Line chart showing mean |proxy_dependence| for a decorrelated symbol falling monotonically from 0.110 at N=1 to 0.050 at N=2 to 0.030 at N=3, with padded-control points at each step landing between the true N and N-1 values.](../figures/symbolic_dose_response.png)

*Figure 1. The core finding in one picture: persistence for a decorrelated symbol falls monotonically as more concurrently-valid symbols are present (solid line), and at each step the padded-shape control (open markers) shows only part of that drop is attributable to the larger action/feature space alone — the remainder requires the competing symbol to be genuinely informative.*

### 7.5 N=3 padded-shape control: the second dose-response step decomposes the same way (`docs/symbolic_stabilization_three_symbol_padded_control.md`)

`cue_validities=[0.95, 0.95, 0.0]`: the N=3 shape, but only two symbols genuinely valid. **Result: all three comparisons are significant, and the padded condition (0.0444) sits strictly between true N=2 (0.0501, d=−3.15, holm p<0.0001) and true N=3 (0.0301, d=6.59, holm p<0.0001).** Of the N2-to-N3 step's total 39.9% drop, roughly 28.5% (0.0501→0.0444) is shape; the remaining roughly 71.5% (0.0444→0.0301) requires the third symbol to be genuinely informative. **This closely replicates the N1-to-N2 decomposition** (≈20%/≈80%), at a structurally independent step of the dose-response curve — convergent evidence that the overall phenomenon is substantially, though not purely, genuine multi-symbol interference rather than an artifact of the growing action space.

## 8. Statistical Analysis

Each experiment above applies Holm-Bonferroni correction within its own pre-registered family (consistent with the companion report's established policy, `docs/multiple_comparison_correction.md`), not across this report as a whole. Every reported "significant"/"supported" verdict above is the corrected verdict. A summary of family sizes and outcomes:

| Experiment | Family size | All key comparisons survive correction? |
|---|---:|---|
| Uncertainty sweep (7.1) | 6 (3 noise × 2 validity) | Yes, all three `v=0.95` cells; floor cells correctly null |
| N=2 identity (7.2) | 4 | Yes, all four |
| N=2 padded control (7.3) | 2 (+1 uncorrected manipulation check) | Yes, both |
| N=3 dose-response (7.4) | 8 | Yes, all eight |
| N=3 padded control (7.5) | 3 (+1 uncorrected manipulation check) | Yes, all three |

No result in this report depends on an uncorrected comparison for its stated verdict.

## 9. Ablation Studies

The two padded-shape controls (Sections 7.3, 7.5) are this report's primary ablations, each isolating the contribution of action/feature-space shape from genuine informational interference at a different point on the dose-response curve. Both controls use a genuine Bernoulli(0.5) dummy symbol, not a degenerate constant-zero feature, specifically so the dummy has real variance and is not trivially easy for the network to learn to ignore — a deliberately conservative choice that, if anything, biases toward *overestimating* the shape contribution, making the ~20-29% shape / ~71-80% interference split a conservative lower bound on the genuine-interference share.

## 10. Failure Analysis

### 10.1 A pre-existing, structurally confounded uncertainty pipeline

Documented in full in `docs/symbolic_stabilization_audit.md` Section 2. A pipeline predating this project's own work (`experiments/run_pipeline.py`) set `DQNAgent`'s `cue_exploration_bias` and `cue_regularization` constructor arguments as a direct function of its own "uncertainty" label, confirmed by reading `agents/dqn_agent.py` directly: `cue_exploration_bias` forces cue-directed action selection with probability equal to the uncertainty value; `cue_regularization` shrinks cue-related feature weights by a factor proportional to `(1 - uncertainty)`. Every existing CDS/SPI-vs-uncertainty number from that pipeline is confounded and was not treated as evidence either way; Section 7.1 above reports the first valid test instead.

### 10.2 A research-handover document whose claimed repository state did not match reality

A later message, framed as a formal project handover, claimed this repository's git history consisted of a single initial commit blocked from pushing by missing SSH authentication. Checked directly before acting on it: no such commit existed anywhere in this repository's history (112 commits on `main` at the time, confirmed via `git log`), and every push throughout this project's history succeeded over HTTPS. The handover's specific empirical claims (a hidden-state reversal experiment's numbers, an orthogonalized-proxy-feature table) were, separately, verified as accurate against the actual committed reports. This is recorded as a reminder that a document's narrative framing and its specific factual claims can diverge, and both must be checked independently rather than one lending credibility to the other.

## 11. Limitations

- **Two symbols is not many symbols.** The dose-response is established at N=1, 2, and 3. Whether it continues at the same rate, plateaus, or changes character at larger N (ten, a hundred, the "billions" scale this project's original motivating vision referenced) is not tested.
- **One agent class.** Every experiment in this report uses the `linear_raw`-equivalent agent. Whether the dose-response and its shape/interference decomposition hold for `neural_raw`, recurrent, or on-policy architectures (all tested for the single-symbol case in the companion report) is not tested here.
- **One validity level.** All genuinely-valid symbols in every experiment are set to 0.95. Whether the interference effect's magnitude depends on the validity level, or on asymmetric validities between concurrently-present symbols, is not tested.
- **Shape decomposition uses one padding choice.** Both padded controls use a genuine Bernoulli(0.5) dummy symbol at the same validity-formula structure as a real symbol, differing only in actual informativeness. Other padding choices (a degenerate constant feature, a differently-distributed dummy) might yield a different shape/interference split; this report's ~20-30% shape estimate should be read as specific to this choice, not a universal constant.
- **Uncertainty (Section 7.1) was tested only as reward-delivery noise**, one specific operationalization, and only on the single-symbol environment, not yet combined with the multi-symbol findings (e.g., does uncertainty modulate the interference effect itself?).
- **The overshadowing/blocking parallel in Section 3 is offered at the level of qualitative prediction, not mechanism.** This report's agents are Q-learning-style value-function approximators trained over thousands of episodes; Rescorla-Wagner-family models describe trial-level associative-strength updates. No claim is made that the same mathematical update rule is operating underneath; only that both predict the same qualitative phenomenon (concurrently-present predictors compete for limited capacity to acquire persistent influence).

## 12. Discussion

The central finding is a genuine extension beyond the companion report's single-cue scope: persistence on a non-causal symbol is not fully explained by that symbol's own validity once other, concurrently-valid symbols are present. A fixed-capacity network sharing its training signal across multiple genuinely-informative relationships retains less persistent dependence on any one of them than it would if that one relationship were the only thing to learn — a result that, unlike the companion report's single-cue findings, has a direct and well-known precedent in the animal-learning literature's cue-competition phenomena (blocking, overshadowing), now demonstrated as a property of reinforcement-learning value functions under intervention rather than classical-conditioning associative strength.

The padded-shape controls matter as much as the headline dose-response. A naive reading of "persistence shrinks as symbol count grows" would be unfalsifiable against the alternative that *anything* which grows the action space shrinks the metric, for uninteresting reasons. Confirming, at two independent steps, that roughly 70-80% of each step's shrinkage requires the additional symbol to be genuinely informative — not just present — is what makes this a claim about *symbolic* interference specifically, rather than a generic statement about larger action spaces.

Read alongside the companion report's capacity-dose-response (effect size shrinking with network width, for a single symbol), this report's symbol-count dose-response is a second, independent instance of the same qualitative pattern along a structurally different axis. Two dose-response curves pointing the same direction, on two different manipulated quantities, is modest but real evidence that both are instances of one underlying mechanism — a fixed-capacity network's limited ability to simultaneously represent multiple, independently-acquired, persistent dependencies — rather than two unrelated findings that happen to agree.

## 13. Future Research

1. Extend the dose-response beyond N=3 to test whether the rate of shrinkage itself changes (plateau, continued linear decline, or acceleration) at larger symbol counts.
2. Retest the dose-response and its shape/interference decomposition for `neural_raw` and recurrent architectures, both already validated for the single-symbol case in the companion report.
3. Asymmetric-validity multi-symbol designs: do symbols at different validity levels interfere with each other differently than symbols at matched validity (the only case tested here)?
4. A second uncertainty operationalization on the multi-symbol environment (e.g. a noisy or time-varying per-symbol validity, rather than reward-delivery noise), to test whether Section 7.1's negative result for S1 generalizes.
5. A direct test of whether the interference effect itself is modulated by outcome uncertainty, combining this report's two separate lines of investigation.
6. A formal, quantitative model (e.g. a Rescorla-Wagner-style shared-error-term account, or an attention-allocation account following Mackintosh or Pearce-Hall) fit to this report's own dose-response numbers, to test whether the qualitative parallel drawn in Section 3/12 survives a quantitative comparison, not just a qualitative one.

## 14. Conclusion

Symbolic stabilization, in the sense this report operationalizes it, is a real and measurable phenomenon distinct from the single-cue non-causal stabilization the companion report established: persistence on one predictive symbol depends not only on that symbol's own validity but on how many other, independently-valid symbols are concurrently competing for the same learning system's limited representational capacity. This is established as a clean, monotonic, three-point dose-response, replicated in direction and rough magnitude of its shape/interference decomposition at two independent steps, and explicitly distinguished from a generic action-space-size artifact by construction. Environmental outcome uncertainty, tested here for the first time validly in this project's history, does not increase this persistence; if anything, the opposite holds. Both findings are reported at the level of evidence actually collected, with every control, caveat, and alternative explanation this project's own standing discipline requires.

## 15. References

1. Rescorla, R. A., & Wagner, A. R. (1972). A theory of Pavlovian conditioning: Variations in the effectiveness of reinforcement and nonreinforcement. In A. H. Black & W. F. Prokasy (Eds.), *Classical Conditioning II: Current Research and Theory* (pp. 64–99). Appleton-Century-Crofts.
2. Kamin, L. J. (1969). Predictability, surprise, attention and conditioning. In B. A. Campbell & R. M. Church (Eds.), *Punishment and Aversive Behavior* (pp. 279–296). Appleton-Century-Crofts.
3. Mackintosh, N. J. (1975). A theory of attention: Variations in the associability of stimuli with reinforcement. *Psychological Review*, 82(4), 276–298.
4. Pearce, J. M., & Hall, G. (1980). A model for Pavlovian learning: Variations in the effectiveness of conditioned but not of unconditioned stimuli. *Psychological Review*, 87(6), 532–552.
