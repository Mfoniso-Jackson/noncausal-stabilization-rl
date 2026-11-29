# Exploratory Model Comparison: Symbol-Count Dose-Response

## Status
This is exploratory, post-hoc analysis on already-collected data (docs/symbolic_stabilization_three_symbol_experiment.md, docs/symbolic_stabilization_extended_dose_response.md), not a new pre-registered hypothesis test. No experiment was run to produce this; all 75 observations (15 seeds x 5 values of N) were already committed before this analysis.

## Per-N summary (for reference; the fits below use all 75 raw observations, not these means)

| N | mean | SEM | n |
|---:|---:|---:|---:|
| 1 | 0.1099 | 0.0009 | 15 |
| 2 | 0.0501 | 0.0003 | 15 |
| 3 | 0.0301 | 0.0006 | 15 |
| 4 | 0.0208 | 0.0004 | 15 |
| 5 | 0.0158 | 0.0004 | 15 |

## Candidate model fits (nonlinear least squares, all 75 raw observations)

| model | params (+/- SE) | R-squared | RSS | AIC | BIC |
|---|---|---:|---:|---:|---:|
| power_law (a * N^b) | 0.1102+/-0.0006, -1.1776+/-0.0105 | 0.9960 | 0.000359 | -914.64 | -910.00 |
| hyperbolic_offset (a / (N + c)) | 0.0842+/-0.0014, -0.2358+/-0.0140 | 0.9945 | 0.000489 | -891.57 | -886.94 |
| exponential (a * exp(b*N)) | 0.1996+/-0.0049, -0.6234+/-0.0157 | 0.9747 | 0.002246 | -777.21 | -772.58 |
| linear (a + b*N) | 0.1106+/-0.0042, -0.0217+/-0.0013 | 0.7993 | 0.017816 | -621.89 | -617.25 |

## Reading
Best-fitting model by AIC: **power_law (a * N^b)** (AIC=-914.64).
