# Symbolic Stabilization: Does Capacity-Sharing Interference Generalize to an On-Policy (PPO) Agent? Testing S18

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_ppo_architecture.md before any of the data below was collected. 30 seeds (not this report's usual 15) per the companion report's own small-sample-noise precedent for PPO specifically.

## Results

| test | group A mean | group B mean | stat | raw p | holm p | Cohen's d | bootstrap diff CI | significant |
|---|---:|---:|---:|---:|---:|---:|---|---|
| N1_own_effect | 0.0166 | 0.0147 | 1.162 | 0.2498 | 0.4996 | 0.305 | [-0.0012, 0.0052] | False |
| N2_own_effect | 0.0386 | 0.0349 | 0.867 | 0.3898 | 0.4996 | 0.228 | [-0.0045, 0.0120] | False |
| interference_N2_vs_N1 | 0.0386 | 0.0166 | 6.146 | 0.0000 | 0.0000 | 1.614 | [0.0153, 0.0289] | True |

## Verdict
N=1 own-effect significant (unexpected if True, given the companion report's n=30 null): False.
N=2 own-effect significant: False.
N2-vs-N1 interference test significant: True.
Reading: N=1 null replicates; N=2 is also null -- S18 not supported, for the same structural reason as the companion report's PPO mechanism: there is no single-symbol effect for multi-symbol competition to interfere with.
