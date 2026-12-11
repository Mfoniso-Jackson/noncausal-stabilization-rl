"""A minimal continuous-action policy-gradient agent, for the continuous-
control half of mission playbook Tier 3 item 10
(env/continuous_control_cue_env.py). None of this project's existing
agents (agents/dqn_agent.py, agents/ppo_agent.py) handle continuous
actions, so this is new, deliberately minimal infrastructure: a Gaussian
policy with a learned mean (tanh-bounded to [-1, 1]) and an externally
annealed, fixed (not learned) standard deviation, a value baseline for
variance reduction, and a batched REINFORCE-with-baseline update -- not a
full PPO-style clipped-surrogate algorithm, since every episode in
MultiSymbolContinuousControlEnv is exactly one decision (one state, one
action, one reward, done), a single-step contextual-bandit problem, not a
multi-step credit-assignment problem; a full PPO would add machinery
(clipping, GAE, minibatch epochs) with nothing for it to do here.

Two design choices were found necessary by direct experimentation before
this was usable for a real own-effect test (a learned log-std, and a
per-episode rather than batched update, both produced large, unstable,
inconsistent-sign sensitivity even for the naive/zero-information
baseline, where the correct policy is a constant near zero regardless of
the cue):

1. The exploration standard deviation is an external, annealed schedule
   value (passed into train_block, exactly like this project's
   established epsilon_schedule convention for DQN agents), never a
   learned parameter. A learned log-std can collapse toward zero before
   the mean has converged, after which single-episode policy-gradient
   noise can drift the (now near-deterministic) mean arbitrarily toward
   the tanh boundary -- the same qualitative failure mode as this
   report's own entropy-collapse finding for PPO (Section 7.9 of the
   companion report), here in a continuous-action, single-step setting.
2. Updates are batched over a block of episodes (gradients averaged
   before a single optimizer step), not applied per-episode -- the
   standard REINFORCE variance-reduction technique, and the direct
   analog of this project's own rollout-block convention (PPO's
   `run_rollout_block`, DQN's own experience-replay batching).
"""

import torch
import torch.nn as nn
import torch.optim as optim


class GaussianPolicyNet(nn.Module):
    def __init__(self, input_dim, hidden_size=16):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(input_dim, hidden_size), nn.ReLU())
        self.mean_head = nn.Linear(hidden_size, 1)
        self.value_head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        h = self.shared(x)
        mean = torch.tanh(self.mean_head(h)).squeeze(-1)
        value = self.value_head(h).squeeze(-1)
        return mean, value


class ContinuousPolicyAgent:
    """Batched REINFORCE-with-baseline over a Gaussian policy with an
    externally-supplied, fixed-per-call standard deviation."""

    def __init__(self, input_dim, seed=0, lr=0.01, hidden_size=16):
        torch.manual_seed(seed)
        self.net = GaussianPolicyNet(input_dim, hidden_size)
        self.optimizer = optim.Adam(self.net.parameters(), lr=lr)

    def mean_action(self, features):
        """Deterministic mean action for a given feature vector -- used
        for the action-sensitivity probe, never for training."""
        x = torch.tensor(features, dtype=torch.float32)
        with torch.no_grad():
            mean, _ = self.net(x)
        return float(mean.clamp(-1.0, 1.0).item())

    def train_block(self, env, num_episodes, std):
        """Runs `num_episodes` independent one-step episodes against
        `env`, exploring with Normal(mean, std), and performs exactly one
        gradient step from the batch-averaged REINFORCE-with-baseline
        loss."""
        self.optimizer.zero_grad()
        total_loss = torch.zeros(())
        for _ in range(num_episodes):
            env.reset()
            x = torch.tensor(env.observation_vector(), dtype=torch.float32)
            mean, value = self.net(x)
            dist = torch.distributions.Normal(mean, std)
            action_t = dist.sample()
            log_prob = dist.log_prob(action_t)
            action = float(action_t.clamp(-1.0, 1.0).item())
            _, reward, _, _ = env.step(action)
            reward_t = torch.tensor(reward, dtype=torch.float32)
            advantage = (reward_t - value).detach()
            policy_loss = -log_prob * advantage
            value_loss = (value - reward_t) ** 2
            total_loss = total_loss + policy_loss + 0.5 * value_loss
        (total_loss / num_episodes).backward()
        self.optimizer.step()
