# Pushing the Memory Ceiling: Reduced-Precision Replay Buffer Storage (item 15/12)

Written and committed before any of the data below is collected.

## Why this experiment, and what it is not

Mission playbook item 15's measured memory ceiling (`docs/mission_playbook.md`
item 15; ~N=20,000-23,000 agents, from replay buffers at ~0.512-0.576
MB/agent against this container's ~15-16GB available) was the natural
next thing to push once both lineages were validated at N=20 and
demonstrated at N=10,000. The first idea tried -- reducing `replay_size`
itself -- was checked informally (not pre-registered, since it never
reached a committed design; this is reported for completeness and
transparency, following this project's practice) across 4 fresh seeds
on the single-symbol lineage: `replay_size=2000` (a 4x reduction from
the validated `8000`) converged to ~0.40-0.42, systematically different
from `replay_size=8000`'s own ~0.35-0.36 (which itself matches P1's
published 0.340). This is a real, substantive finding, not noise --
a shorter replay memory changes how responsively the feedback loop
tracks its own recently-changed validity, shifting its equilibrium to
a different attractor. **`replay_size` is therefore not used as a
memory lever anywhere in this project**, and this finding is recorded
here rather than discarded.

The actual lever used instead: `agents/dqn_agent_batched.py::BatchedDQNAgent`
now accepts `replay_dtype` (default `torch.float32`, byte-identical to
its original behavior) and `replay_action_dtype` (default `torch.long`),
letting the replay buffers be stored at reduced precision
(`torch.float16` for state/reward/done, `torch.int8` for action, which
is always small and bounded by `action_size`) while every sampled value
is cast back up to float32/long immediately in `train_step()`, before
any arithmetic. This changes only how much memory the buffer occupies
at rest, never any computation -- unlike `replay_size`, which changes
how much history is actually remembered. This was checked the same way
before committing to it: 3 fresh seeds on the single-symbol lineage
showed essentially identical trajectories between `float32`/`long` and
`float16`/`int8` storage (final-validity differences of 0.0000-0.0001,
consistent with float16 rounding, not a shifted equilibrium) -- a
qualitatively different result from the `replay_size` check, which is
exactly why this lever is trusted and `replay_size` is not. All existing
unit tests (109) still pass with the new parameters at their
backward-compatible defaults.

New memory ceiling, calculated the same way as item 15's existing one:
single-symbol (`state_size=6`) drops from 0.512 to 0.232 MB/agent;
multi-symbol (`state_size=7`) drops from 0.576 to 0.264 MB/agent --
roughly a 2.2x reduction, pushing the safe ceiling (12GB budget) from
~23,437/~20,833 to ~51,724/~45,454 agents for the two lineages
respectively.

## Design

**Validation (both lineages, N=20, matching the existing validated
designs exactly except for the new storage dtype):**
- Single-symbol: reproduces
  `experiments/population_endogenous_validity_vectorized_validation_experiment.py`'s
  own design exactly, with `BatchedDQNAgent` constructed with
  `replay_dtype=torch.float16, replay_action_dtype=torch.int8`.
  15 fresh runs, `seed_base = 97,000,000 + run_index*100`.
- Multi-symbol: reproduces
  `experiments/population_multisymbol_endogenous_validity_vectorized_validation_experiment.py`'s
  own design exactly, same dtype change. 15 fresh runs,
  `seed_base = 98,000,000 + run_index*100`.
- **Pass/fail criterion (identical to every prior validation in this
  lineage)**: `<=10%` relative error vs. P1's published mean (0.340,
  single-symbol) and P2's published mean (0.162097, multi-symbol).

**Scale-up (both lineages, N=40,000 -- comfortably under both new
ceilings, 4x past the already-demonstrated N=10,000):**
- Only run if the corresponding validation above passes.
- Reuses the validated `replay_dtype=torch.float16,
  replay_action_dtype=torch.int8` configuration.
- 15 fresh runs each. Single-symbol: `seed_base = 99,000,000 +
  run_index*100`. Multi-symbol: `seed_base = 100,000,000 +
  run_index*100`.

## Pre-registered analyses

**Validation**: as stated above, descriptive 10% relative-error
tolerance against each lineage's own already-published N=20 mean.

**Scale-up, primary (mean-field consistency, descriptive)**: relative
error vs. the single-symbol lineage's existing references (P1's 0.340,
P4's 0.340121) and the multi-symbol lineage's existing references
(P2's 0.162097, P5's 0.163149) -- the same two-reference check already
used for each lineage's own N=10,000 scale-up. Consistent if both are
`<=10%`.

**Scale-up, secondary (pre-registered variance-scaling F-test)**:
against the N=100 sequential-implementation variance for each lineage
(P4's for single-symbol, P5's for multi-symbol), predicted ratio
`100/40,000 = 0.0025`. Consistent if `p>=0.05`. No Holm correction
needed (single test per lineage).

## What would make this informative either way

A validation failure at this dtype would mean float16/int8 storage is
not as numerically free as the same-seed check above suggested at
N=20 and full training length -- worth knowing, since it would mean
even this lever needs a different design (e.g. float16 only for
state/next_state, keeping reward/done at float32, since reward is the
quantity accumulated into the TD target and may be more precision-
sensitive than state features).

A scale-up failure (mean or variance not consistent) at N=40,000 after
validation passed at N=20 would suggest the dtype's safety does not
hold at larger population sizes specifically -- a genuinely different
and more concerning finding than a simple validation failure, since it
would mean this lever is scale-dependent in a way the N=20 check could
not detect.

Both passing would mean the memory ceiling has now been genuinely
pushed, not just estimated differently, for both lineages -- a sixth
population-size point for each (after N=20 sequential, N=100
sequential/not-applicable-for-multi-at-this-config, N=20 batched
float32, N=10,000 batched float32, N=20 batched float16/int8,
N=40,000 batched float16/int8), still far short of literal billions,
exactly as item 12's own honest ceiling continues to state.
