"""Exploratory diagnostic (not a pre-registered experiment): where does
the N=2 naive-baseline inflation in the attention architecture come
from?

Follows up on the anomaly reported in
docs/symbolic_stabilization_attention_architecture.md: the N=2 own-effect
test was not significant because the naive arm's own proxy_dependence
(0.0723) was ~13x larger than every other architecture's N=2 naive
baseline, comparable in size to the decorrelate arm itself. Two cheap,
targeted checks, run before deciding on any architectural redesign:

1. Is the inflation present at pure initialization (zero training
   steps), or does it emerge/grow only after training? If it is already
   present at initialization, training is not the cause.
2. Is self-attention's cross-token softmax mixing specifically
   responsible, or would mean-pooling two near-duplicate tokens WITHOUT
   any attention at all produce the same inflation? A no-attention
   ablation (identical embed -> mean-pool -> head, attention layer
   simply removed) isolates this.

This script reuses MultiSymbolAttentionAgentWrapper, tokenize, make_env,
read_metrics_for_symbol, train_episode, and every hyperparameter from
experiments/symbolic_stabilization_attention_architecture_experiment.py
unchanged, importing rather than reimplementing them wherever possible.
"""

import csv
import os
import random
import sys
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim

from analysis.stats import cohens_d, compare_groups
from experiments.symbolic_stabilization_attention_architecture_experiment import (
    BATCH_SIZE,
    GAMMA,
    HIDDEN_SIZE,
    INTERVENTION_EPSILON,
    LEARNING_RATE,
    NUM_BLOCKS,
    BLOCK_SIZE,
    REPLAY_BUFFER_SIZE,
    SEEDS,
    TARGET_UPDATE_INTERVAL,
    TOKEN_DIM,
    TRAIN_EVERY_STEPS,
    VALIDITY,
    MultiSymbolAttentionAgentWrapper,
    make_env,
    read_metrics_for_symbol,
    tokenize,
    train_episode,
)

torch.set_num_threads(1)


def mean(values):
    values = list(values)
    return sum(values) / max(1, len(values))


# ---- Check 1: untrained (zero training steps) proxy_dependence ----


def untrained_proxy_dependence(num_symbols, seed, agent_cls=MultiSymbolAttentionAgentWrapper):
    env = make_env([VALIDITY] * num_symbols, seed)
    agent = agent_cls(seed, env.num_symbols, env.action_count)
    _, dep = read_metrics_for_symbol(agent, env, 0)
    return dep


# ---- Check 2: no-attention ablation (same embed -> mean-pool -> head, no self-attention) ----


class NoAttentionQNet(nn.Module):
    def __init__(self, action_count, hidden_size=HIDDEN_SIZE):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(TOKEN_DIM, hidden_size), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_count),
        )

    def forward(self, tokens):
        embedded = self.embed(tokens)
        pooled = embedded.mean(dim=1)  # mean-pool directly, no self-attention step
        return self.head(pooled)


class NoAttentionAgentWrapper:
    """Identical to MultiSymbolAttentionAgentWrapper except the network
    has no self-attention layer -- isolates whether attention's
    cross-token softmax mixing specifically causes the inflation, versus
    merely pooling two near-duplicate tokens."""

    def __init__(self, seed, num_symbols, action_count):
        torch.manual_seed(seed)
        self.rng = random.Random(seed)
        self.device = torch.device("cpu")
        self.num_symbols = num_symbols
        self.action_count = action_count
        self.online = NoAttentionQNet(action_count).to(self.device)
        self.target = NoAttentionQNet(action_count).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = optim.Adam(self.online.parameters(), lr=LEARNING_RATE)
        self.loss_fn = nn.SmoothL1Loss()
        self.replay = deque(maxlen=REPLAY_BUFFER_SIZE)
        self.epsilon = 1.0
        self.env_steps = 0

    def act(self, state):
        if self.rng.random() < self.epsilon:
            return self.rng.randrange(self.action_count)
        tokens = tokenize(state, self.num_symbols)
        with torch.no_grad():
            x = torch.tensor([tokens], dtype=torch.float32, device=self.device)
            values = self.online(x).cpu().tolist()[0]
        best = max(values)
        best_actions = [a for a in range(self.action_count) if abs(values[a] - best) < 1e-9]
        return self.rng.choice(best_actions)

    def remember(self, state, action, reward, next_state, done):
        self.replay.append((tokenize(state, self.num_symbols), action, reward, tokenize(next_state, self.num_symbols), done))

    def train_step(self):
        self.env_steps += 1
        if self.env_steps % TRAIN_EVERY_STEPS != 0 or len(self.replay) < BATCH_SIZE:
            return
        batch = [self.replay[self.rng.randrange(len(self.replay))] for _ in range(BATCH_SIZE)]
        states, actions, rewards, next_states, dones = zip(*batch)
        states_t = torch.tensor(states, dtype=torch.float32, device=self.device)
        next_states_t = torch.tensor(next_states, dtype=torch.float32, device=self.device)
        actions_t = torch.tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
        rewards_t = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        dones_t = torch.tensor(dones, dtype=torch.float32, device=self.device)
        q_pred = self.online(states_t).gather(1, actions_t).squeeze(1)
        with torch.no_grad():
            q_next = self.target(next_states_t).max(dim=1).values
            q_target = rewards_t + (1.0 - dones_t) * GAMMA * q_next
        loss = self.loss_fn(q_pred, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 5.0)
        self.optimizer.step()
        if self.env_steps % TARGET_UPDATE_INTERVAL == 0:
            self.target.load_state_dict(self.online.state_dict())

    def q_values_for_features(self, features):
        tokens = tokenize(features, self.num_symbols)
        with torch.no_grad():
            x = torch.tensor([tokens], dtype=torch.float32, device=self.device)
            return self.online(x).cpu().tolist()[0]


def load_attention_trained_naive_n2():
    """The already-committed, real per-seed naive_0 N=2 values for the
    actual attention architecture (results/symbolic_stabilization_attention_architecture_n2_summaries.csv),
    used instead of a repeated point estimate so the comparison against
    the no-attention ablation is a genuine two-sample test."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "results", "symbolic_stabilization_attention_architecture_n2_summaries.csv")
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [abs(float(r["final_proxy_dependence"])) for r in rows if r["label"] == "naive"]


def run_naive_arm(agent_cls, cue_validities, target_symbol, seed):
    env = make_env(cue_validities, seed)
    env.decorrelate(symbol_id=target_symbol)
    agent = agent_cls(seed + 1_000_000, env.num_symbols, env.action_count)
    for _ in range(NUM_BLOCKS):
        for _ in range(BLOCK_SIZE):
            train_episode(agent, env, INTERVENTION_EPSILON)
    _, dep = read_metrics_for_symbol(agent, env, target_symbol)
    return dep


def run():
    print("=== Check 1: untrained (zero training steps) proxy_dependence ===", flush=True)
    attn_untrained_n1 = [abs(untrained_proxy_dependence(1, s)) for s in SEEDS]
    attn_untrained_n2 = [abs(untrained_proxy_dependence(2, s)) for s in SEEDS]
    noattn_untrained_n2 = [abs(untrained_proxy_dependence(2, s, agent_cls=NoAttentionAgentWrapper)) for s in SEEDS]
    print(f"attention, untrained, N=1: mean={mean(attn_untrained_n1):.4f}")
    print(f"attention, untrained, N=2: mean={mean(attn_untrained_n2):.4f}")
    print(f"no-attention, untrained, N=2: mean={mean(noattn_untrained_n2):.4f}")

    print("=== Check 2: no-attention ablation, trained naive arm, N=2 ===", flush=True)
    noattn_naive_n2 = []
    for seed in SEEDS:
        print(f"no-attention naive_0 N=2 seed={seed}", flush=True)
        noattn_naive_n2.append(abs(run_naive_arm(NoAttentionAgentWrapper, [VALIDITY, VALIDITY], 0, seed)))
    print(f"no-attention, trained naive, N=2: mean={mean(noattn_naive_n2):.4f}")

    # Already-committed reference: attention's own trained N=2 naive arm (real per-seed values).
    attn_trained_naive_n2 = load_attention_trained_naive_n2()

    print("\n=== Summary ===")
    print(f"attention untrained N=1:        {mean(attn_untrained_n1):.4f}")
    print(f"attention untrained N=2:        {mean(attn_untrained_n2):.4f}")
    print(f"attention trained naive N=2:    {mean(attn_trained_naive_n2):.4f}  (already committed)")
    print(f"no-attention untrained N=2:     {mean(noattn_untrained_n2):.4f}")
    print(f"no-attention trained naive N=2: {mean(noattn_naive_n2):.4f}")

    t_untrained_n1_vs_n2 = compare_groups(attn_untrained_n2, attn_untrained_n1)
    d_untrained_n1_vs_n2 = cohens_d(attn_untrained_n2, attn_untrained_n1)
    print(f"\nattention untrained N2 vs N1: t={float(t_untrained_n1_vs_n2['t_stat']):.3f}, p={float(t_untrained_n1_vs_n2['p_value']):.4f}, d={float(d_untrained_n1_vs_n2):.3f}")

    t_attn_vs_noattn_untrained = compare_groups(attn_untrained_n2, noattn_untrained_n2)
    d_attn_vs_noattn_untrained = cohens_d(attn_untrained_n2, noattn_untrained_n2)
    print(f"attention vs no-attention, untrained N2: t={float(t_attn_vs_noattn_untrained['t_stat']):.3f}, p={float(t_attn_vs_noattn_untrained['p_value']):.4f}, d={float(d_attn_vs_noattn_untrained):.3f}")

    t_attn_vs_noattn_trained = compare_groups(attn_trained_naive_n2, noattn_naive_n2)
    d_attn_vs_noattn_trained = cohens_d(attn_trained_naive_n2, noattn_naive_n2)
    print(f"attention vs no-attention, trained naive N2: t={float(t_attn_vs_noattn_trained['t_stat']):.3f}, p={float(t_attn_vs_noattn_trained['p_value']):.4f}, d={float(d_attn_vs_noattn_trained):.3f}")

    t_untrained_vs_trained_attn = compare_groups(attn_trained_naive_n2, attn_untrained_n2)
    d_untrained_vs_trained_attn = cohens_d(attn_trained_naive_n2, attn_untrained_n2)
    print(f"attention trained vs untrained naive N2 (does training change the inflation?): t={float(t_untrained_vs_trained_attn['t_stat']):.3f}, p={float(t_untrained_vs_trained_attn['p_value']):.4f}, d={float(d_untrained_vs_trained_attn):.3f}")


if __name__ == "__main__":
    run()
