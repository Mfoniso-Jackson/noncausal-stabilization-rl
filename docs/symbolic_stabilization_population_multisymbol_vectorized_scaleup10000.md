# Does the Multi-Symbol Batched Implementation's Payoff Hold at N=10,000?

Written and committed before any data for this experiment is
collected, mirroring `docs/symbolic_stabilization_population_vectorized_scaleup10000.md`'s
own design for the single-symbol lineage, applied here to the
multi-symbol lineage now that its batched implementation
(`env/multi_symbol_cue_validity_env_batched.py::BatchedMultiSymbolCueValidityEnv`)
has passed its own validation gate at N=20
(`docs/symbolic_stabilization_population_multisymbol_vectorized_validation.md`,
0.30% relative error vs. P2).

## Why this experiment, and why now

The single-symbol lineage went from a validated N=20 batched
implementation straight to demonstrating its payoff at N=10,000. The
multi-symbol lineage is now at the equivalent point: validated at
N=20, payoff not yet demonstrated at any larger scale. Unlike the
single-symbol case, the multi-symbol lineage already has a *second*
published population-size data point to check against --
`docs/symbolic_stabilization_population_scaleup_equilibrium_validity_dose_response.md`
(P5)'s own `real` condition (companion validity 0.95) at N=100,
sequential implementation, which is structurally the same test as
P2's `interacting_n2_real` arm. Recomputed directly from P5's own
committed checkpoint
(`results/population_scaleup_equilibrium_validity_dose_response_checkpoint.csv`):
mean 0.163149, SD 0.001950, n=15.

Feasibility was checked directly before writing this document:
`run_interacting` at `population_size=1000` took 21.95s (one run).
The multi-symbol environment's slightly larger per-agent state
(`feature_dim=7` vs. the single-symbol environment's 6) means a
slightly higher replay-buffer memory footprint, calculated directly:
~0.597MB/agent vs. the single-symbol lineage's 0.512MB/agent, so
N=10,000 needs ~5.97GB -- comfortably inside this container's
measured ~15-16GB available (vs. the single-symbol run's own ~5.12GB
at the same population size), and nowhere near the ~51.2GB that made
N=100,000 infeasible for the single-symbol lineage.

## Design

Reuses `experiments/population_multisymbol_endogenous_validity_vectorized_validation_experiment.py::run_interacting`
unmodified via monkey-patching `POPULATION_SIZE`, exactly as the
single-symbol N=10,000 scale-up reused its own validation module's
`run_interacting`.

- `POPULATION_SIZE = 10,000`
- `NUM_RUNS = 15`
- Every other parameter identical to the N=20 validation run: two
  symbols, companion fixed at `V_CEIL=0.95`, `BLOCK_SIZE=50`,
  `ACQUISITION_ROUNDS=60`, `V_FLOOR=0.1`, `K_GAIN=5.0`,
  `EPSILON_START=1.0`, `EPSILON_END=0.04`, identical agent
  hyperparameters.
- `seed_base = 96,000,000 + run_index*100` (a fresh seed range,
  distinct from every other experiment in this project, including the
  single-symbol N=10,000 run's own `95,000,000+` range and this
  lineage's own N=20 validation run's `91,000,000+` range).

## Pre-registered analyses

**Primary (mean-field consistency, descriptive)**: mean final-
acquisition-round validity (target symbol) across the 15 runs,
compared against both P2's own N=20 mean (0.162097) and P5's own
N=100 mean (0.163149). **Consistent with mean-field convergence** if
the relative error vs. *both* means is `<= 10%` -- the identical rule
used for the single-symbol N=10,000 scale-up.

**Secondary (pre-registered variance-scaling F-test)**: two-sided
F-test of H0: the true variance ratio between this run (N=10,000) and
P5's own N=100 variance equals the 1/N-predicted value
(`100/10,000 = 0.01`), using the identical `variance_ratio_f_test`
formula as P6/the single-symbol N=10,000 scale-up. **Consistent with
1/N scaling** if `p >= 0.05`. No Holm correction needed (a single
test, not a family).

## What would make this result informative either way

Both consistent: the mean-field argument now has independent support
in both the single-symbol and multi-symbol lineages, strengthening the
case that this project's population-level findings in general
converge toward a deterministic infinite-population limit, not just
this one mechanism.

Mean consistent but variance not: would suggest the multi-symbol
feedback loop's variance-shrinkage rate differs from the single-symbol
case's own, worth investigating rather than assuming the same
mechanism applies identically to both environments.

Mean not consistent: would indicate a bug in
`BatchedMultiSymbolCueValidityEnv` or its interaction with
`BatchedDQNAgent` at this scale not caught by the N=20 validation gate
-- the implementation should not be trusted for any multi-symbol
population size this large until investigated and fixed.
