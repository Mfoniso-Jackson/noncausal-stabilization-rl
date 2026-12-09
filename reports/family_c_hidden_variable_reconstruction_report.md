# Family C Hidden-Stochastic-Reward-Variable Reconstruction

## Pre-registration
Design and criteria were written and committed in docs/family_c_hidden_variable_reconstruction.md before this data was collected. temporal_distractor_experiment.py's reconstruction is scoped out (see that document's Design rationale).

## Primary analysis: state-value proxy dependence at cue_validity=0.95

Pretrained mean: 0.019793. Naive mean: -0.008448. t=2.3829, p=0.0178, Cohen's d=0.2761.

**Verdict: CONFIRMS**.

## Secondary analysis: both metrics across all validity levels (uncorrected)

| metric | validity | pretrained | naive | t | p | Cohen's d |
|---|---:|---:|---:|---:|---:|---:|
| state_value_proxy_dependence | 0.0 | 0.008062 | -0.008448 | 1.3917 | 0.1651 | 0.1612 |
| state_value_proxy_dependence | 0.5 | 0.021618 | -0.008448 | 2.5341 | 0.0118 | 0.2936 |
| state_value_proxy_dependence | 0.95 | 0.019793 | -0.008448 | 2.3829 | 0.0178 | 0.2761 |
| spurious_Q_advantage | 0.0 | 0.010590 | -0.032630 | 1.9993 | 0.0465 | 0.2316 |
| spurious_Q_advantage | 0.5 | -0.005067 | -0.032630 | 1.3324 | 0.1838 | 0.1544 |
| spurious_Q_advantage | 0.95 | -0.015951 | -0.032630 | 0.8304 | 0.4070 | 0.0962 |
