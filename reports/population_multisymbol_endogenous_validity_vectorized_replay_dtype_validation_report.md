# Reduced-Precision Replay Buffer Storage: Validation Against P2 (item 15)

## Pre-registration
Design and the 10% relative-error tolerance were written and committed in docs/symbolic_stabilization_population_vectorized_replay_dtype_scaleup.md before any data below was collected.

## Result
New mean final-acquisition-round validity (target symbol, float16/int8 storage): 0.162959 (SD=0.004471, n=15).
P2's own mean (N=20, 2 symbols, float32/long storage, sequential): 0.162097.
Relative error vs. P2 mean: 0.5316%.

**Verdict: VALIDATED**
