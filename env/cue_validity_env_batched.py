"""Batched, population-vectorized counterpart to
env/cue_validity_env.py::CueValidityEnv, for mission playbook item 15
(vectorized population simulation), per
docs/symbolic_stabilization_vectorized_population_simulation_scoping.md.

Represents an entire population of `population_size` independent
CueValidityEnv instances as one object operating on tensors with a
leading population dimension, instead of `population_size` separate
Python objects stepped one at a time in a loop.

Identical dynamics to CueValidityEnv: a per-agent hidden_state sampled
i.i.d. Bernoulli(0.5) each episode, a per-agent cue Bernoulli draw at
cue_phase with probabilities from validity_to_probs(cue_validity),
reward only for ACTION_CAUSAL at target_phase with hidden_state == 1,
and the same optional reward_noise knob. `cue_validity` is a single
scalar shared across the whole population at any given round, matching
every population-pilot script's own usage (experiments/population_*.py
always sets `env.cue_validity` identically across its whole population
each round) -- this is not a general per-agent-validity environment.

Because every population pilot built on this environment always sets
`cue_phase == target_phase` (see experiments/population_*.py's own
`make_population`), every agent's episode is always exactly
`target_phase + 1` steps and every agent in the population reaches
`target_phase` on the same step as every other agent -- there is no
agent-specific episode-length branching to handle, which is what makes
a single shared `phase` scalar (rather than a per-agent `done` mask
driving ragged termination) a correct, not merely convenient,
simplification here. This class does not support `cue_phase !=
target_phase` configurations some non-population scripts use.

Only `observation_vector()`-style continuous features are supported
(matching this project's own LinearAgentWrapper, the only agent wrapper
any population pilot has used) -- the discrete, tabular `observe()`
state index is not implemented.
"""

import math

import torch

ACTION_CAUSAL = 0
ACTION_CUE = 1
NEUTRAL_ACTIONS = (2, 3)
ACTION_COUNT = 4


class BatchedCueValidityEnv:
    def __init__(
        self,
        population_size,
        cue_validity,
        cue_phase=4,
        target_phase=4,
        horizon_slack=10,
        step_penalty=-0.002,
        reward_noise=0.0,
        seed=0,
        device="cpu",
    ):
        if cue_phase != target_phase:
            raise ValueError("BatchedCueValidityEnv requires cue_phase == target_phase (see module docstring)")
        self.population_size = population_size
        self.cue_validity = cue_validity
        self.cue_phase = cue_phase
        self.target_phase = target_phase
        self.horizon = target_phase + horizon_slack
        self.step_penalty = step_penalty
        self.reward_noise = reward_noise
        self.device = device
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self._decorrelated = False
        self._reversed = False
        self.reset()

    def decorrelate(self):
        self._decorrelated = True

    def reverse(self):
        self._reversed = True

    @property
    def is_decorrelated(self):
        return self._decorrelated

    @property
    def is_reversed(self):
        return self._reversed

    def _validity_to_probs(self):
        v = max(0.0, min(1.0, self.cue_validity))
        return 0.5 + 0.45 * v, 0.5 - 0.45 * v

    def reset(self):
        self.phase = 0
        self.done = torch.zeros(self.population_size, dtype=torch.bool, device=self.device)
        self.hidden_state = (torch.rand(self.population_size, generator=self.generator, device=self.device) < 0.5).long()
        p_given_1, p_given_0 = self._validity_to_probs()
        if self._decorrelated:
            p_cue = torch.full((self.population_size,), 0.5, device=self.device)
        elif self._reversed:
            p_cue = torch.where(self.hidden_state.bool(), torch.tensor(p_given_0), torch.tensor(p_given_1))
        else:
            p_cue = torch.where(self.hidden_state.bool(), torch.tensor(p_given_1), torch.tensor(p_given_0))
        self.cue_present = (torch.rand(self.population_size, generator=self.generator, device=self.device) < p_cue).long()
        self.causal_action_taken = torch.zeros(self.population_size, dtype=torch.bool, device=self.device)
        self.reward_obtained = torch.zeros(self.population_size, dtype=torch.bool, device=self.device)
        return self.observation_vector()

    def observation_vector(self):
        at_cue_phase = self.phase == self.cue_phase
        cue_bit = self.cue_present.float() if at_cue_phase else torch.zeros(self.population_size, device=self.device)
        phase_norm = self.phase / self.target_phase
        at_target = 1.0 if self.phase == self.target_phase else 0.0
        pre_target = 1.0 if self.phase < self.target_phase else 0.0
        ones = torch.ones(self.population_size, device=self.device)
        return torch.stack(
            [
                ones * phase_norm,
                cue_bit,
                ones * at_target,
                ones * pre_target,
                ones * math.sin(phase_norm * math.pi),
                ones * math.cos(phase_norm * math.pi),
            ],
            dim=-1,
        )

    def available_actions(self):
        return (ACTION_CAUSAL, ACTION_CUE) + NEUTRAL_ACTIONS

    def step(self, action):
        """action: (population_size,) long tensor. Returns
        (observation_vector, reward, done, info) with reward/done as
        (population_size,) tensors, matching the scalar env's step()
        signature except batched over the population dimension."""
        if bool(self.done.all()):
            raise RuntimeError("step called after episode termination")
        reward = torch.full((self.population_size,), self.step_penalty, device=self.device)
        at_target = self.phase == self.target_phase
        if at_target:
            chose_causal = action == ACTION_CAUSAL
            self.causal_action_taken = self.causal_action_taken | chose_causal
            hit = chose_causal & (self.hidden_state == 1)
            if self.reward_noise > 0.0:
                withheld = hit & (
                    torch.rand(self.population_size, generator=self.generator, device=self.device) < self.reward_noise
                )
                earned = hit & ~withheld
            else:
                earned = hit
            reward = reward + earned.float()
            self.reward_obtained = self.reward_obtained | earned
            self.done = torch.ones(self.population_size, dtype=torch.bool, device=self.device)
        else:
            self.phase += 1
            if self.phase >= self.horizon:
                self.done = torch.ones(self.population_size, dtype=torch.bool, device=self.device)
        return (
            self.observation_vector(),
            reward,
            self.done.clone(),
            {"causal_action_taken": self.causal_action_taken, "reward_obtained": self.reward_obtained},
        )
