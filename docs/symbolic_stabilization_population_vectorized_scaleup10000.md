# Vectorized Population Simulation at Scale: N=10,000 (item 15 continuation)

## Why this experiment, and why now

`docs/symbolic_stabilization_population_vectorized_validation.md`
validated that the batched implementation
(`agents/dqn_agent_batched.py::BatchedDQNAgent`,
`env/cue_validity_env_batched.py::BatchedCueValidityEnv`) reproduces
P1's published 20-agent equilibrium within a 10% relative-error
tolerance (realized: 0.03%). That validation is necessary but not
sufficient to call the vectorized-rewrite project done: the entire
point of building it
(`docs/symbolic_stabilization_vectorized_population_simulation_scoping.md`
Section 5) was to make population sizes far beyond 100 agents
tractable, and that payoff has not yet been demonstrated, only made
possible in principle.

Before writing this document, feasibility was checked directly (not
assumed): one `run_interacting` call at population size 1,000 took
35.67s; at population size 10,000 it took 239.83s (~4 minutes),
against this project's own measured sequential-implementation rate
(~0.22-0.27ms/agent-episode, linear in population size) which would
put one 10,000-agent run at roughly 3.1 hours -- a real, large
speedup (~47x), though the scaling is sub-linear in population size
rather than flat (cost grows with N, just much more slowly than the
sequential implementation's 1:1 growth), consistent with replay-buffer
memory traffic growing with population size even though the per-step
compute is one vectorized operation regardless of N. This matters for
anyone reusing this implementation at a size nothing here has tested:
it is not free past this point, it is merely much cheaper than before.

This experiment runs the already-validated batched implementation at
**population size 10,000** -- 100x beyond P4's own already-published
100-agent scale-up, and 500x beyond P1's original 20-agent pilot --
for two purposes at once: (1) demonstrating the vectorized rewrite's
actual payoff (a population size the sequential implementation cannot
reach in any practical sitting), and (2) extending the mean-field/
convergence argument toward the billions-of-agents question
(mission playbook item 12) with a dramatically larger data point than
any brute-force increment in this project's history, since this
implementation's own validated correctness makes that point trustworthy
to collect for the first time.

## Design

**Arm:** the interacting arm only, identical in spirit to the
validation run -- this experiment's question is about the equilibrium
mean/variance at a new population size, not about any new statistical
comparison between arms.

**Population size:** 10,000 agents/run.

**Number of runs:** 15, matching every prior pilot in this lineage's
(P1, P4, and the vectorized validation's) own convention.

**Hyperparameters, round structure, feedback rule:** unchanged from
P1/P4/the validation run -- lr=0.015, gamma=0.95, replay_size=8000,
batch_size=32, target_update=50, train_frequency=4, BLOCK_SIZE=50,
ACQUISITION_ROUNDS=60, POST_ROUNDS=30, V_FLOOR=0.1, V_CEIL=0.95,
K_GAIN=5.0, epsilon annealed 1.0->0.04 over the acquisition budget.
This experiment changes exactly one variable versus the validation run
(population size, 20->10,000), following this project's own standing
one-variable-at-a-time discipline.

**Seeds:** fresh and disjoint from every seed range any prior pilot
or the validation run has used (`seed_base = 95,000,000 +
run_index*100` for run_index in 0..14).

## Pre-registered analyses

**Primary (descriptive consistency check, not a significance test
against a null):** this experiment's own 15-run mean final-acquisition-
round validity, compared against P1's published mean (0.340249,
recomputed from P1's own committed trajectory checkpoint -- P1's own
report states 0.340 to three decimals) and P4's published mean
(0.340121, recomputed the same way from P4's own committed trajectory
checkpoint -- P4's own report also states only three decimals,
0.3401). Reading rule, fixed before data collection: **consistent with
mean-field convergence** if the relative error against both P1's and
P4's means is within 10% (the same tolerance the validation run used,
reused here as a reasonable band for "the same underlying equilibrium",
not re-derived from this specific comparison); **inconsistent** if it
is not. This experiment's own realized SD is also reported descriptively
(for the mean-field argument's qualitative case: does variance keep
shrinking as N grows further), but is not part of this primary
reading rule.

**Secondary (pre-registered): a variance-scaling F-test against P4's
own published N=100 variance**, following exactly the same method
`docs/symbolic_stabilization_population_scaleup500_equilibrium_validity_dose_response.md`
(P6) used against P5 -- two-sided F-test of H0: true variance ratio
equals the 1/N-predicted value. P4's own realized SD, recomputed from
its committed trajectory checkpoint, is 0.004607 (n=15); the predicted
ratio for this comparison is 100/10,000 = 0.01. F_stat = (Var_10000 /
0.01) / Var_100, compared against F(df1=n_10000-1, df2=n_100-1);
two-sided p-value via `scipy.stats.f`. Reading rule: **consistent with
1/N scaling** if p >= 0.05; **not consistent** if p < 0.05 (a single
test, so no Holm correction is needed -- unlike P6's four-condition
family, this experiment has exactly one condition).

## What would make this result informative either way

A mean within tolerance and a variance ratio consistent with 1/N
scaling would be the fourth point (after N=20 sequential, N=100
sequential, N=20 batched) supporting convergence toward an
infinite-population limit, now from a batched implementation
reaching a population two orders of magnitude larger than any
brute-force pilot in this project's history -- real, not merely
possible, progress on the mean-field argument.

A mean within tolerance but a variance ratio *inconsistent* with 1/N
scaling (e.g., if replay-buffer memory pressure or some other batched-
implementation artifact introduces excess per-population noise at very
large N) would be a genuinely informative negative result about this
specific implementation, not about the underlying phenomenon -- it
would mean the batched implementation's own numerical behavior changes
qualitatively at scale in a way the N=20 validation could not have
caught, and would need investigating before trusting it at any larger
N still.

A mean *outside* tolerance would be the most serious outcome: it would
mean the N=20 validation gate was not sufficient to catch a scale-
dependent implementation bug (for instance, a replay-buffer indexing
or random-sampling issue that only manifests with enough population
dimension size), and the batched implementation would need to be
pulled from service until found and fixed, regardless of what the
variance test shows.

## Non-goals

This does not attempt population size 100,000 or any size beyond
10,000 -- that remains a further, separate step if this one succeeds.
This does not test the multi-symbol population modules (P2/P3/P5/P6),
which still have no batched counterpart. This does not change any
existing closed experiment's script.
