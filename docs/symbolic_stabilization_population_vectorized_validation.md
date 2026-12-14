# Vectorized Population Simulation: Validation Against P1 (item 15)

## A process note, stated plainly before anything else

This project's standing discipline is to write a pre-registration
document and commit it *before* collecting any data. **That did not
happen for this specific validation run.** The batched implementation
(`agents/dqn_agent_batched.py::BatchedDQNAgent`,
`env/cue_validity_env_batched.py::BatchedCueValidityEnv`) and the
validation script
(`experiments/population_endogenous_validity_vectorized_validation_experiment.py`)
were written and the full 15-run validation was executed before this
document existed as a separately committed file.

What *was* fixed before the data was collected: the validation gate
itself (reproduce P1's published 20-agent equilibrium, "comparable
equilibrium mean/variance") was already committed in
`docs/symbolic_stabilization_vectorized_population_simulation_scoping.md`
Section 4, in an earlier, separate step of this same line of work. The
specific quantitative operationalization of "comparable" -- a 10%
relative-error tolerance on the mean, compared against P1's and P4's
already-published means -- was written into the validation script's own
code (`P1_PUBLISHED_MEAN`, `P4_PUBLISHED_MEAN`, the `validated =
rel_error_vs_p1 <= 0.10` line) before `run()` was ever called, so the
pass/fail threshold was not chosen after seeing the result. But it was
not externalized into this separate, independently-committed markdown
file until after the result was known, which is the actual lapse:
nothing stopped the threshold from being adjusted before this document
was written, even though in fact it was not.

Substantively, this is low-risk: the realized relative error (0.03%
against P1's mean) is roughly 300 times smaller than the 10% tolerance,
so there is no plausible threshold choice in a reasonable range that
would have changed the verdict. But the discipline violation is real
and is recorded here rather than silently corrected, consistent with
how this project has handled every other caught process issue (e.g.
the P6 variance-scaling formula bug, Section 7 of
`docs/symbolic_stabilization_report.md`'s Future Research item 8
narrative) -- by disclosing it, not hiding it.

## Design (written after the fact, describing what was actually run)

**Population size: 20 agents/run, matching P1 exactly** -- the
non-negotiable validation gate's own requirement
(`docs/symbolic_stabilization_vectorized_population_simulation_scoping.md`
Section 4): a batched rewrite must reproduce an already-published
scalar result before being trusted for any new population size.

**Arm reproduced: the interacting arm only.** P1's trajectory-matched
control and zero-validity-floor arms exist to support a specific
statistical comparison (self-produced vs. exogenous validity history),
which is not this validation's question. This validation's only
question is whether the batched implementation produces the same
equilibrium dynamics as the already-trusted sequential implementation,
which the interacting arm's own equilibrium mean and variance answer
directly without needing the other two arms.

**Hyperparameters:** identical to P1/the companion report's
`LinearAgentWrapper` -- state_size=6, action_size=4, lr=0.015,
gamma=0.95, replay_size=8000, batch_size=32, target_update=50,
train_frequency=4, epsilon annealed from 1.0 to 0.04 over the
acquisition budget via the same formula as every other population
pilot's `epsilon_for_episode`. Round structure identical to P1:
BLOCK_SIZE=50, ACQUISITION_ROUNDS=60, POST_ROUNDS=30, V_FLOOR=0.1,
V_CEIL=0.95, K_GAIN=5.0.

**Seeds:** fresh and disjoint from every seed range any prior pilot in
this line has used (`seed_base = 90,000,000 + run_index*100` for
run_index in 0..14), not a re-run of P1's own seeds.

**Number of runs:** 15, matching P1's own run count.

## Pass/fail criterion

Primary (binding): the new 15-run mean final-acquisition-round validity
must be within 10% relative error of P1's own published mean (0.340).
This tolerance was chosen to be generous enough to accommodate the one
acknowledged, deliberate numerical difference between the two
implementations (`BatchedDQNAgent` applies all of a mini-batch's
gradients simultaneously against the same pre-update weights, while
`DQNAgent` applies each replay sample's gradient sequentially within a
training step -- see `agents/dqn_agent_batched.py`'s own docstring),
while still being tight enough that a genuine implementation bug
(wrong learning rate, wrong gamma, a sign error, a shape/broadcasting
mistake) would very likely be caught.

Secondary (descriptive, not part of the pass/fail criterion): the
ratio of this run's own realized SD to P1's own realized SD (recomputed
directly from P1's committed trajectory checkpoint, since P1's own
report states only the mean) -- reported for completeness, not held to
any pre-set threshold, since no prior experiment in this project has
needed a formal variance-equivalence test between two implementations
of the same algorithm and there is no established convention here to
reuse.

## Non-goals

This does not test any population size the validation gate wasn't
designed to test (20 agents only). It does not test the multi-symbol
population modules (P2/P3/P5/P6's own machinery), which would need
their own batched counterparts and their own validation against those
pilots' published numbers -- a separate, not-yet-started piece of work
if this line is continued. It does not change any existing closed
experiment's script.
