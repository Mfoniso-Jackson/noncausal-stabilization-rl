"""Batched, population-vectorized counterpart to agents/dqn_agent.py,
built for mission playbook item 15 (vectorized population simulation),
per docs/symbolic_stabilization_vectorized_population_simulation_scoping.md.

Implements the same algorithm as DQNAgent -- a linear Q-function, replay
buffer, target-network update cadence, and manual clipped-residual
gradient step -- but holds an entire population's weights, replay
buffers, and training state in batched torch tensors with a leading
population dimension, so training `population_size` agents for one
environment step is one vectorized tensor operation instead of
`population_size` sequential Python-level updates.

One acknowledged, deliberate numerical difference from DQNAgent: DQNAgent
applies each replay sample's gradient sequentially within a training
step (each sample's update uses the weights already modified by the
previous sample in the same mini-batch), while this class applies all
`batch_size` samples' gradients simultaneously against the same
pre-update weights (the standard vectorized mini-batch gradient-descent
formulation). This is a common, equivalent formulation of mini-batch SGD,
not a different algorithm; for this project's small learning rate and
batch size the discrepancy is expected to be negligible. This is not
assumed -- it is exactly what the non-negotiable validation gate in the
scoping document (reproduce P1's published 20-agent equilibrium) is
there to confirm.

Does not reproduce DQNAgent's `cue_exploration_bias`/`cue_regularization`
options (unused by every population-pilot script this project has built
-- see experiments/population_*.py's own LinearAgentWrapper usage, which
never sets either away from 0.0) or its `_cue_directed_action` method
(built for a different, grid-based environment, not any cue-validity
population pilot).

`replay_dtype` (default `torch.float32`, byte-identical to this class's
original behavior) is an opt-in storage-only optimization for mission
playbook item 15's memory ceiling: when set to `torch.float16`, the
state/reward/done replay buffers (and, via `replay_action_dtype`, the
action buffer, default `torch.long` -> opt-in `torch.int8`) are stored
at reduced precision, halving (state/reward/done) or an eighth
(action, bounded by action_size which is always small) their memory,
while every value is cast back up to float32/long immediately after
being sampled in train_step(), before any arithmetic -- so this changes
only how much memory the replay buffer occupies at rest, never any
computation. This is not assumed to be free: unlike this storage
change, reducing `replay_size` itself was found (informally, before
any pre-registration) to shift the population feedback loop's own
equilibrium, so it is not used as a memory lever anywhere in this
project; this dtype change is checked by its own validation gate
before being trusted, exactly as every other change to this lineage
has been.
"""

import torch


class BatchedDQNAgent:
    def __init__(
        self,
        population_size,
        state_size,
        action_size,
        seed=0,
        lr=0.015,
        gamma=0.95,
        replay_size=8000,
        batch_size=32,
        target_update=50,
        train_frequency=4,
        device="cpu",
        replay_dtype=torch.float32,
        replay_action_dtype=torch.long,
    ):
        self.population_size = population_size
        self.state_size = state_size
        self.action_size = action_size
        self.lr = lr
        self.gamma = gamma
        self.replay_size = replay_size
        self.batch_size = batch_size
        self.target_update = target_update
        self.train_frequency = train_frequency
        self.device = device
        self.replay_dtype = replay_dtype
        self.replay_action_dtype = replay_action_dtype

        self.generator = torch.Generator(device=device).manual_seed(seed)

        self.weights = (
            torch.rand((population_size, action_size, state_size + 1), generator=self.generator, device=device) * 0.06
            - 0.03
        )
        self.target_weights = self.weights.clone()

        self.replay_state = torch.zeros((population_size, replay_size, state_size), dtype=replay_dtype, device=device)
        self.replay_next_state = torch.zeros(
            (population_size, replay_size, state_size), dtype=replay_dtype, device=device
        )
        self.replay_action = torch.zeros((population_size, replay_size), dtype=replay_action_dtype, device=device)
        self.replay_reward = torch.zeros((population_size, replay_size), dtype=replay_dtype, device=device)
        self.replay_done = torch.zeros((population_size, replay_size), dtype=replay_dtype, device=device)
        self._replay_ptr = 0
        self._replay_count = 0

        self.env_steps = 0
        self.train_steps = 0

    def q_values(self, state_batch, target=False):
        """state_batch: (population_size, state_size) or
        (population_size, batch_size, state_size). Returns Q-values with
        the same leading shape(s) plus a trailing action_size dim."""
        weights = self.target_weights if target else self.weights
        ones_shape = state_batch.shape[:-1] + (1,)
        features = torch.cat([state_batch, torch.ones(ones_shape, device=self.device)], dim=-1)
        if features.dim() == 2:
            return torch.einsum("pf,paf->pa", features, weights)
        return torch.einsum("pbf,paf->pba", features, weights)

    def act(self, state_batch, epsilon, training=True):
        """state_batch: (population_size, state_size). epsilon: a single
        scalar shared across the whole population for this call, matching
        every population-pilot script's own usage (one epsilon value per
        episode, identical across all agents in the population)."""
        q = self.q_values(state_batch, target=False)
        greedy = torch.argmax(q, dim=-1)
        if not training:
            return greedy
        rand_mask = torch.rand((self.population_size,), generator=self.generator, device=self.device) < epsilon
        random_actions = torch.randint(
            0, self.action_size, (self.population_size,), generator=self.generator, device=self.device
        )
        return torch.where(rand_mask, random_actions, greedy)

    def remember(self, state_batch, action_batch, reward_batch, next_state_batch, done_batch):
        idx = self._replay_ptr
        self.replay_state[:, idx] = state_batch.to(self.replay_dtype)
        self.replay_next_state[:, idx] = next_state_batch.to(self.replay_dtype)
        self.replay_action[:, idx] = action_batch.to(self.replay_action_dtype)
        self.replay_reward[:, idx] = reward_batch.to(self.replay_dtype)
        self.replay_done[:, idx] = done_batch.to(self.replay_dtype)
        self._replay_ptr = (idx + 1) % self.replay_size
        self._replay_count = min(self._replay_count + 1, self.replay_size)

    def train_step(self):
        self.env_steps += 1
        if self.env_steps % self.train_frequency != 0:
            return
        count = self._replay_count
        if count < self.batch_size:
            return

        idx = torch.randint(0, count, (self.population_size, self.batch_size), generator=self.generator, device=self.device)
        pop_idx = torch.arange(self.population_size, device=self.device).unsqueeze(1)
        # Cast back up to float32/long immediately after sampling, before any
        # arithmetic -- replay_dtype/replay_action_dtype only ever affect
        # storage, never computation (see module docstring).
        states = self.replay_state[pop_idx, idx].float()
        next_states = self.replay_next_state[pop_idx, idx].float()
        actions = self.replay_action[pop_idx, idx].long()
        rewards = self.replay_reward[pop_idx, idx].float()
        dones = self.replay_done[pop_idx, idx].float()

        next_q = self.q_values(next_states, target=True)
        max_next_q = next_q.max(dim=-1).values
        target = rewards + self.gamma * max_next_q * (1.0 - dones)

        pred_q = self.q_values(states, target=False)
        pred = pred_q.gather(-1, actions.unsqueeze(-1)).squeeze(-1)

        error = (pred - target).clamp(-2.0, 2.0)

        ones = torch.ones((self.population_size, self.batch_size, 1), device=self.device)
        features = torch.cat([states, ones], dim=-1)
        action_one_hot = torch.nn.functional.one_hot(actions, num_classes=self.action_size).float()
        grad = torch.einsum("pb,pba,pbf->paf", error, action_one_hot, features) / self.batch_size
        self.weights = self.weights - self.lr * grad

        self.train_steps += 1
        if self.train_steps % self.target_update == 0:
            self.target_weights = self.weights.clone()
