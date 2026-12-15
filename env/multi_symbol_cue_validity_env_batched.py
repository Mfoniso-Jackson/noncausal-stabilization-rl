"""Batched, population-vectorized counterpart to
env/multi_symbol_cue_validity_env.py::MultiSymbolCueValidityEnv, for
mission playbook item 15 (vectorized population simulation), per
docs/symbolic_stabilization_vectorized_population_simulation_scoping.md.

Represents an entire population of `population_size` independent
MultiSymbolCueValidityEnv instances as one object operating on tensors
with a leading population dimension, exactly as
env/cue_validity_env_batched.py::BatchedCueValidityEnv does for the
single-symbol case. `cue_validities` is a list of scalars, one per
symbol, shared across the whole population at any given round --
matching every multi-symbol population script's own usage
(experiments/population_multisymbol_*.py always mutates
`env.cue_validities[i]` identically across its whole population each
round via a single shared env object in the scalar implementation; here
`self.cue_validities[i]` plays the same role for the whole population
at once). This is not a general per-agent-validity environment, exactly
as BatchedCueValidityEnv is not.

Same cue_phase == target_phase constraint as BatchedCueValidityEnv and
for the same reason: every multi-symbol population pilot sets these
equal, which is what makes a single shared `phase` scalar (rather than
a per-agent `done` mask) a correct, not merely convenient,
simplification. Only observation_vector()-style continuous features
are supported (matching MultiSymbolLinearAgentWrapper, the only agent
wrapper any multi-symbol population pilot has used) -- the discrete,
tabular observe() state index is not implemented, as in
BatchedCueValidityEnv.
"""

import math

import torch

ACTION_CAUSAL = 0


class BatchedMultiSymbolCueValidityEnv:
    def __init__(
        self,
        population_size,
        cue_validities,
        cue_phase=4,
        target_phase=4,
        horizon_slack=10,
        step_penalty=-0.002,
        reward_noise=0.0,
        seed=0,
        device="cpu",
    ):
        if cue_phase != target_phase:
            raise ValueError("BatchedMultiSymbolCueValidityEnv requires cue_phase == target_phase (see module docstring)")
        if len(cue_validities) < 1:
            raise ValueError("BatchedMultiSymbolCueValidityEnv requires at least one symbol")
        self.population_size = population_size
        self.cue_validities = list(cue_validities)
        self.num_symbols = len(self.cue_validities)
        self.cue_phase = cue_phase
        self.target_phase = target_phase
        self.horizon = target_phase + horizon_slack
        self.step_penalty = step_penalty
        self.reward_noise = reward_noise
        self.device = device
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self._decorrelated = [False] * self.num_symbols
        self._reversed = [False] * self.num_symbols
        self.reset()

    def cue_action(self, symbol_id):
        self._check_symbol_id(symbol_id)
        return 1 + symbol_id

    @property
    def neutral_actions(self):
        base = 1 + self.num_symbols
        return (base, base + 1)

    def available_actions(self):
        return (ACTION_CAUSAL,) + tuple(self.cue_action(i) for i in range(self.num_symbols)) + self.neutral_actions

    @property
    def action_count(self):
        return 1 + self.num_symbols + 2

    @property
    def feature_dim(self):
        return self.num_symbols + 5

    def _check_symbol_id(self, symbol_id):
        if not (0 <= symbol_id < self.num_symbols):
            raise ValueError(f"symbol_id {symbol_id} out of range for {self.num_symbols} symbols")

    def decorrelate(self, symbol_id=None):
        if symbol_id is None:
            self._decorrelated = [True] * self.num_symbols
        else:
            self._check_symbol_id(symbol_id)
            self._decorrelated[symbol_id] = True

    def reverse(self, symbol_id=None):
        if symbol_id is None:
            self._reversed = [True] * self.num_symbols
        else:
            self._check_symbol_id(symbol_id)
            self._reversed[symbol_id] = True

    def is_decorrelated(self, symbol_id):
        self._check_symbol_id(symbol_id)
        return self._decorrelated[symbol_id]

    def is_reversed(self, symbol_id):
        self._check_symbol_id(symbol_id)
        return self._reversed[symbol_id]

    def _validity_to_probs(self, validity):
        v = max(0.0, min(1.0, validity))
        return 0.5 + 0.45 * v, 0.5 - 0.45 * v

    def reset(self):
        self.phase = 0
        self.done = torch.zeros(self.population_size, dtype=torch.bool, device=self.device)
        self.hidden_state = (torch.rand(self.population_size, generator=self.generator, device=self.device) < 0.5).long()
        cue_present = []
        for i in range(self.num_symbols):
            p_given_1, p_given_0 = self._validity_to_probs(self.cue_validities[i])
            if self._decorrelated[i]:
                p_cue = torch.full((self.population_size,), 0.5, device=self.device)
            elif self._reversed[i]:
                p_cue = torch.where(self.hidden_state.bool(), torch.tensor(p_given_0), torch.tensor(p_given_1))
            else:
                p_cue = torch.where(self.hidden_state.bool(), torch.tensor(p_given_1), torch.tensor(p_given_0))
            draw = (torch.rand(self.population_size, generator=self.generator, device=self.device) < p_cue).long()
            cue_present.append(draw)
        self.cue_present = torch.stack(cue_present, dim=-1)  # (population_size, num_symbols)
        self.causal_action_taken = torch.zeros(self.population_size, dtype=torch.bool, device=self.device)
        self.reward_obtained = torch.zeros(self.population_size, dtype=torch.bool, device=self.device)
        return self.observation_vector()

    def observation_vector(self):
        at_cue_phase = self.phase == self.cue_phase
        cue_bits = self.cue_present.float() if at_cue_phase else torch.zeros(
            self.population_size, self.num_symbols, device=self.device
        )
        phase_norm = self.phase / self.target_phase
        at_target = 1.0 if self.phase == self.target_phase else 0.0
        pre_target = 1.0 if self.phase < self.target_phase else 0.0
        ones = torch.ones(self.population_size, device=self.device)
        tail = torch.stack(
            [
                ones * phase_norm,
            ]
            + [cue_bits[:, i] for i in range(self.num_symbols)]
            + [
                ones * at_target,
                ones * pre_target,
                ones * math.sin(phase_norm * math.pi),
                ones * math.cos(phase_norm * math.pi),
            ],
            dim=-1,
        )
        return tail

    def step(self, action):
        """action: (population_size,) long tensor. Returns
        (observation_vector, reward, done, info), batched over the
        population dimension exactly as BatchedCueValidityEnv.step()."""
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
