# Reduced-Precision Replay Buffer Storage: Validation Against P1 (item 15)

## Pre-registration
Design and the 10% relative-error tolerance were written and committed in docs/symbolic_stabilization_population_vectorized_replay_dtype_scaleup.md before any data below was collected.

## Result
New mean final-acquisition-round validity (float16/int8 storage): 0.340542 (SD=0.012098, n=15).
P1's own mean (N=20, float32/long storage, sequential): 0.34.
Relative error vs. P1 mean: 0.1593%.

**Verdict: VALIDATED**
