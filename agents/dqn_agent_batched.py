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

        self.generator = torch.Generator(device=device).manual_seed(seed)

        self.weights = (
            torch.rand((population_size, action_size, state_size + 1), generator=self.generator, device=device) * 0.06
            - 0.03
        )
        self.target_weights = self.weights.clone()

        self.replay_state = torch.zeros((population_size, replay_size, state_size), device=device)
        self.replay_next_state = torch.zeros((population_size, replay_size, state_size), device=device)
        self.replay_action = torch.zeros((population_size, replay_size), dtype=torch.long, device=device)
        self.replay_reward = torch.zeros((population_size, replay_size), device=device)
        self.replay_done = torch.zeros((population_size, replay_size), device=device)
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
        self.replay_state[:, idx] = state_batch
        self.replay_next_state[:, idx] = next_state_batch
        self.replay_action[:, idx] = action_batch
        self.replay_reward[:, idx] = reward_batch
        self.replay_done[:, idx] = done_batch.float()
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
        states = self.replay_state[pop_idx, idx]
        next_states = self.replay_next_state[pop_idx, idx]
        actions = self.replay_action[pop_idx, idx]
        rewards = self.replay_reward[pop_idx, idx]
        dones = self.replay_done[pop_idx, idx]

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
