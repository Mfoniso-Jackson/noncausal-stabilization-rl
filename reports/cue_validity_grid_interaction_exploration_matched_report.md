# Grid neural_interaction_only: Exploration-Matched Confirmation

## Pre-registration
Design and criteria were written and committed in docs/cue_validity_grid_interaction_exploration_matched.md before this data was collected. decorrelate is reused unchanged (15 seeds); naive_exploration_matched is new (15 seeds, same seed values, annealed epsilon schedule matching decorrelate's acquisition phase instead of the original fixed low intervention epsilon).

## Results

| validity | decorrelate | naive (exploration-matched) | t | raw p | holm p | Cohen's d | has effect | reversed-direction survives |
|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0.5 | 0.0148 | 0.0097 | 1.179 | 0.2483 | 0.2483 | 0.446 | False | False |
| 0.95 | 0.0364 | 0.0097 | 3.833 | 0.0007 | 0.0013 | 1.449 | True | False |

## Verdict
Diagnosis confirmed (reversed-direction result at v=0.5 does not survive with exploration matched): True.
