# Vectorized Population Simulation: A Scoping Document (No Code, No Data)

Written in response to mission playbook item 12 ("the true population/
ecosystem-scale claim"), at the user's explicit request to scope a path
toward the originally-motivating billions-agent question rather than run
a further brute-force increment. **No code has been written and no data
has been collected for this.** This is a design proposal, not a pre-
registration: it fixes no hypothesis, no success criteria, and no
experimental parameters. If and when this line of work is picked up, the
actual next step is to write the batched implementation described below
and validate it against already-published results, before any new
population size is tested with it.

## 1. Why the current approach cannot reach anywhere near "billions"

P1 (`docs/symbolic_stabilization_population_endogenous_validity.md`)
through P5 (`docs/symbolic_stabilization_population_scaleup_equilibrium_validity_dose_response.md`)
all train a population by looping over agents one at a time in plain
Python (`for env, agent in zip(envs, agents): ...` in every
`experiments/population_*.py` script's `train_round`), using
`agents/dqn_agent.py`'s dependency-free, pure-Python `DQNAgent` -- no
numpy, no torch, no batching across agents at all.

This session measured the real cost directly rather than guessing: a
single 100-agent, 60-round (3,000-episode-per-agent) acquisition run
took 66.1s (single-cue, P4's module) and 80.0s (multi-symbol, the new
P5 module) -- **0.22-0.27ms per agent-episode**, and this scales
linearly with population size because the loop is sequential. Taking
that measured rate at face value:

| Population size | Estimated time for one such run |
|---:|---|
| 100 (already run, P4/P5) | 66-80 seconds |
| 500 | ~5.5-6.7 minutes |
| 1,000 | ~11-13 minutes |
| 10,000 | ~1.8-2.2 hours |
| 100,000 | ~18-22 hours |
| 1,000,000 | ~7.6-9.3 days |
| 1,000,000,000 (one billion) | ~21-25 *years* |

(These are per-run estimates; P4/P5's own full pre-registered designs
need 15-45 such runs per experiment, multiplying the totals further.)
Literal brute-force simulation cannot reach billions at any practical
increment -- this is a hard architectural ceiling set by the sequential,
pure-Python training loop, not a patience or budget problem that a
longer background task could solve.

## 2. What already makes a batched rewrite tractable to build

- `requirements.txt` already pins `numpy>=1.26` and `torch>=2.5`, and
  two agents already in this repository --
  `agents/ppo_agent.py` and `agents/continuous_policy_agent.py` -- are
  already torch-based. There is in-repo precedent and convention for a
  tensor-based agent; there simply isn't one yet for this lineage's
  `DQNAgent`.
- `DQNAgent` itself (`agents/dqn_agent.py`) is a tiny linear Q-learner:
  a `(action_size, state_size+1)` weight matrix, `q_values` is one
  matmul against that matrix, and `train_step` samples a per-agent
  replay batch and applies one gradient step. None of this has any
  cross-agent dependency -- every operation batches cleanly by adding
  a leading population dimension: weights become
  `(population_size, action_size, state_size+1)`, `q_values` becomes
  one batched matmul, and training becomes one batched update across
  the whole population per round instead of `population_size`
  sequential Python-level updates.
- `env/cue_validity_env.py::CueValidityEnv` and
  `env/multi_symbol_cue_validity_env.py::MultiSymbolCueValidityEnv` are
  both simple, fixed-horizon, per-phase Bernoulli-draw POMDPs with no
  cross-episode state beyond a handful of scalars. These also batch
  cleanly: `hidden_state`/cue draws become `(population_size,)` tensors,
  and `step()` becomes one vectorized operation taking a batched action
  tensor and returning batched rewards/observations, rather than
  `population_size` separate Python objects stepped one at a time.
- The one piece of per-agent loop logic that belongs to neither the
  agent nor the environment is `population_mean_proxy_dependence` (in
  every `experiments/population_*.py` script), which currently calls
  `read_metrics`/`read_metrics_for_symbol` once per agent in a Python
  loop. This also needs a batched counterpart, but is a small function,
  not a new subsystem.

## 3. What would actually get built

- **`agents/dqn_agent_batched.py`** (name indicative): the identical
  update rule as `DQNAgent` -- same learning rate, gamma, epsilon
  schedule, replay mechanics, target-network update cadence -- but with
  every agent's weights, replay buffer, and gradient step living in one
  batched torch tensor with a leading population dimension. This is a
  parallel numerical implementation of the same algorithm, not a new
  algorithm.
- **Batched counterparts to `CueValidityEnv` and
  `MultiSymbolCueValidityEnv`**: one environment object representing
  an entire population at once, with `reset()`/`step()` operating on
  batched tensors instead of Python scalars.
- **A batched `population_mean_proxy_dependence`.**
- **The round-based orchestration loop itself barely changes.**
  `run_interacting`, `run_floor`, and friends already treat "the
  population" as the unit of work each round; only what happens inside
  `make_population` and `train_round` changes from "loop over agents"
  to "one batched tensor op."

## 4. The non-negotiable validation gate

Before a batched implementation is trusted for any population size
nothing has tested yet, it must first reproduce an already-published
scalar result: re-run P1's exact 20-agent design with the new batched
code (fresh seeds, same parameters) and confirm the same qualitative
pattern and a comparable equilibrium mean/variance to P1's and P4's
already-published numbers (0.340 at 20 agents, 0.3401 at 100). This is
not optional and is not a formality -- it is the same discipline this
project already applies to every new architecture or environment
(mission playbook; the companion report's own cross-architecture and
cross-environment replications), and it is exactly what P4 and P5 did
for the *population size* axis specifically: each validated itself
against the prior pilot's own published means before its own result
was trusted. A batched rewrite that cannot reproduce 20-agent P1 within
noise has no business being used to claim anything about 10,000 or
10,000,000 agents.

## 5. The honest new ceiling

A correctly-batched torch implementation plausibly makes populations
of 10,000-100,000+ agents tractable in wall-clock time comparable to
today's 100-agent runs, since the sequential Python-level loop is
replaced by a small, fixed number of vectorized tensor operations per
round regardless of population size (the actual speedup depends on
hardware -- a GPU would do much better than this session's CPU-only
container, where the gain is still real but comes mainly from avoiding
Python-interpreter overhead per agent, not from parallel hardware).

**This is still four to five orders of magnitude short of literal
billions.** Reaching 10,000-100,000 agents is a genuine, large
improvement over the 100-agent ceiling this project has validated so
far, and worth building for its own sake -- but it does not, by itself,
let anyone honestly claim the billions-scale question has been
answered by direct simulation. Any write-up of this work must state
that gap plainly rather than imply the rewrite closes it.

## 6. How this combines with a mean-field argument

A validated batched implementation reaching 10,000+ agents would add
several more empirical points to a curve P4 and P5 already started
without naming it as such: the equilibrium mean stayed essentially flat
from 20 to 100 agents (P1: 0.340, P4: 0.3401; P3: 0.340/0.292/0.162,
P5: 0.3412/0.2910/0.1631, all within 0.0012) while run-to-run variance
visibly shrank (P5's Cohen's d values, 13.2-20.2, are larger than P3's
own 5.1-12.9 at the identical mean difference -- a tighter-spread
signature, not a bigger effect). That pattern is exactly what a law-of-
large-numbers argument predicts as population size grows toward an
infinite-population (mean-field) limit: if the *mean* has already
converged and the *variance* shrinks at a measurable, predictable rate,
a small number of validated empirical points (20, 100, and a handful
of batched-implementation points at 1,000-100,000) could support a
falsifiable, quantified extrapolation to arbitrarily large N -- without
ever literally simulating more than ~100,000 agents. This was the other
option considered alongside this scoping request; the two are
complementary, not competing, and a future session could pursue either
or both once this document's rewrite exists and is validated.

## 7. Explicit non-goals of this document

- This does not propose running anything yet. No experiment is
  pre-registered here.
- This does not commit to a specific population-size target for any
  future experiment.
- This does not change, or propose changing, any existing closed
  experiment's script (`agents/dqn_agent.py` and every
  `experiments/population_*.py` script referenced above stay exactly
  as published).
- This is not a claim that the vectorized rewrite is necessary before
  any further population-scale work can happen -- the mean-field
  argument in Section 6 could, in principle, be pursued on its own
  using only the data P1-P5 already collected, with at most one or two
  more brute-force increments (which remain tractable up to roughly
  1,000-10,000 agents even without this rewrite, per Section 1's own
  table).
