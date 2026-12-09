# Uncertainty Axis: New Noise=0.3 Point (for S25's extended-model held-out test)

## Pre-registration
Design and criteria were written and committed in docs/symbolic_stabilization_mechanistic_model_extension.md before this data was collected. Reuses run_decorrelate_arm/run_naive_arm from the proportional-interference-under-uncertainty experiment unchanged; only reward_noise=0.3 is new, at 40 seeds, N=1 and N=2.

## Retention ratio at noise=0.3

N=1 mean |proxy_dependence|: 0.072941
N=2 mean |proxy_dependence|: 0.034196
Retention ratio: 0.468815 (46.88%)

## For comparison (already established, S20, 40 seeds)

| noise | N1 | N2 | retention ratio |
|---:|---:|---:|---:|
| 0.0 | 0.1104 | 0.0498 | 45.11% |
| 0.3 | 0.0729 | 0.0342 | 46.88% |
| 0.6 | 0.0393 | 0.0195 | 49.75% |
