# Joint Capacity x Representation x Intervention Sweep

## Pre-registration
Design and criteria were written and committed in docs/cue_validity_capacity_representation_intervention.md before this data was collected.

## Primary analysis: does the capacity dose-response generalize beyond neural_raw x decorrelate?

| representation | intervention | width 16 mean | width 64 mean | t | p | Cohen's d | holm p | declines | survives correction |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| neural_raw | reverse | 0.1344 | 0.1675 | -2.996 | 0.0057 | -1.132 | 0.0170 | False | True |
| neural_interaction_only | decorrelate | 0.0269 | 0.0191 | 1.578 | 0.1258 | 0.596 | 0.2515 | True | False |
| neural_interaction_only | reverse | 0.1526 | 0.1658 | -1.421 | 0.1665 | -0.537 | 0.2515 | False | False |

**Verdict: DOES NOT GENERALIZE** (0/3 cells decline significantly after correction).

## Secondary analysis: own-effect checks at each new width (uncorrected)

| representation | intervention | width | treatment | naive | p | Cohen's d | has effect |
|---|---|---:|---:|---:|---:|---:|---|
| neural_raw | reverse | 16 | 0.1344 | 0.1800 | 0.0003 | -1.568 | False |
| neural_raw | reverse | 64 | 0.1675 | 0.1897 | 0.0001 | -1.731 | False |
| neural_interaction_only | decorrelate | 16 | 0.0269 | 0.0117 | 0.0037 | 1.196 | True |
| neural_interaction_only | decorrelate | 64 | 0.0191 | 0.0166 | 0.5877 | 0.207 | False |
| neural_interaction_only | reverse | 16 | 0.1526 | 0.1880 | 0.0003 | -1.570 | False |
| neural_interaction_only | reverse | 64 | 0.1658 | 0.1880 | 0.0007 | -1.436 | False |
