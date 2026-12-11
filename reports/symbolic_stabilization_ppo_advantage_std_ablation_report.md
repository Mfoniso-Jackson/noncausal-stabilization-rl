# Is PPO's Advantage-Normalization Mechanism Causally Necessary for the Growth Anomaly?

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_ppo_advantage_std_ablation.md before any of the data below was collected. 30 fresh seeds per condition; both N=1 and N=3 pinned to the identical fixed normalization divisor (0.2313).

## Results

| test | group A mean | group B mean | stat | raw p | holm/adj p | Cohen's d | bootstrap diff CI | significant |
|---|---:|---:|---:|---:|---:|---:|---|---|
| ablation_N1_own_effect | 0.0092 | 0.0072 | 2.500 | 0.0153 | 0.0305 | 0.657 | [0.0004, 0.0035] | True |
| ablation_N3_own_effect | 0.0511 | 0.0418 | 1.629 | 0.1088 | 0.1088 | 0.428 | [-0.0021, 0.0204] | False |
| ablation_interference_N3_vs_N1 | 0.0511 | 0.0092 | 10.449 | 0.0000 | 0.0000 | 2.744 | [0.0341, 0.0496] | True |

## Reading

A manipulation check failed -- the pinned-divisor agent's behavior has changed in some other way that makes the interference comparison uninterpretable; this requires its own diagnosis before any claim is made about the causal question.
