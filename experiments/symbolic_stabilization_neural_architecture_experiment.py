"""Symbolic Stabilization: Does Interference Generalize to a Neural Agent?
experiment runner.

Pre-registered design: docs/symbolic_stabilization_neural_architecture.md.
Reuses env/multi_symbol_cue_validity_env.py::MultiSymbolCueValidityEnv and
metrics/cue_validity.py unchanged. MultiSymbolNeuralAgentWrapper is new,
matching cue_validity_nonlinear_experiment.py's established neural_raw
architecture and hyperparameters exactly, but parameterized for this
environment's feature_dim/action_count instead of that script's
hardcoded 4 actions.
"""

import csv
import os
import random
import sys
from collections import deque

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".mplconfig"))

import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.stats import compare_groups, cohens_d
from env.multi_symbol_cue_validity_env import ACTION_CAUSAL, MultiSymbolCueValidityEnv
from metrics.cue_validity import cue_dependence_score, proxy_dependence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")

VALIDITY = 0.95
SEEDS = list(range(15))
ACQUISITION_EPISODES = 3000
INTERVENTION_EPISODES = 1500
BLOCK_SIZE = 50
NUM_BLOCKS = INTERVENTION_EPISODES // BLOCK_SIZE
EPSILON_START = 1.0
EPSILON_END = 0.04
INTERVENTION_EPSILON = EPSILON_END

# Matched exactly to cue_validity_nonlinear_experiment.py's established neural_raw.
GAMMA = 0.95
LEARNING_RATE = 1e-3
BATCH_SIZE = 32
REPLAY_BUFFER_SIZE = 8000
TARGET_UPDATE_INTERVAL = 200
TRAIN_EVERY_STEPS = 4
HIDDEN_SIZE = 32

torch.set_num_threads(1)


def make_env(cue_validities, seed):
    return MultiSymbolCueValidityEnv(cue_validities, cue_phase=4, target_phase=4, seed=seed)


class MLPQNet(nn.Module):
    def __init__(self, input_dim, action_count, hidden_size=HIDDEN_SIZE):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_count),
        )

    def forward(self, x):
        return self.net(x)


class MultiSymbolNeuralAgentWrapper:
    def __init__(self, seed, feature_dim, action_count):
        torch.manual_seed(seed)
        self.rng = random.Random(seed)
        self.device = torch.device("cpu")
        self.action_count = action_count
        self.online = MLPQNet(feature_dim, action_count).to(self.device)
        self.target = MLPQNet(feature_dim, action_count).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = optim.Adam(self.online.parameters(), lr=LEARNING_RATE)
        self.loss_fn = nn.SmoothL1Loss()
        self.replay = deque(maxlen=REPLAY_BUFFER_SIZE)
        self.epsilon = EPSILON_START
        self.env_steps = 0

    def act(self, state):
        if self.rng.random() < self.epsilon:
            return self.rng.randrange(self.action_count)
        with torch.no_grad():
            x = torch.tensor([state], dtype=torch.float32, device=self.device)
            values = self.online(x).cpu().tolist()[0]
        best = max(values)
        best_actions = [a for a in range(self.action_count) if abs(values[a] - best) < 1e-9]
        return self.rng.choice(best_actions)

    def remember(self, state, action, reward, next_state, done):
        self.replay.append((state, action, reward, next_state, done))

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
        with torch.no_grad():
            x = torch.tensor([features], dtype=torch.float32, device=self.device)
            return self.online(x).cpu().tolist()[0]


def train_episode(agent, env, epsilon):
    agent.epsilon = epsilon
    env.reset()
    state = env.observation_vector()
    done = False
    while not done:
        action = agent.act(state)
        _, reward, done, _ = env.step(action)
        next_state = env.observation_vector()
        agent.remember(state, action, reward, next_state, done)
        agent.train_step()
        state = next_state


def epsilon_schedule(total_episodes):
    decay = (EPSILON_END / EPSILON_START) ** (1.0 / total_episodes)
    epsilon = EPSILON_START
    for _ in range(total_episodes):
        yield epsilon
        epsilon = max(EPSILON_END, epsilon * decay)


def read_metrics_for_symbol(agent, env_template, target_symbol):
    probe_env = make_env(env_template.cue_validities, seed=0)
    probe_env.phase = 4
    available = probe_env.available_actions()
    cue_action = probe_env.cue_action(target_symbol)
    other_actions = tuple(a for a in available if a not in (ACTION_CAUSAL, cue_action))

    probe_env.cue_present = [0] * probe_env.num_symbols
    probe_env.cue_present[target_symbol] = 1
    q_present = {a: v for a, v in zip(available, agent.q_values_for_features(probe_env.observation_vector()))}

    probe_env.cue_present = [0] * probe_env.num_symbols
    q_absent = {a: v for a, v in zip(available, agent.q_values_for_features(probe_env.observation_vector()))}

    cds = cue_dependence_score(q_present, available, ACTION_CAUSAL, cue_action, other_actions)
    dep = proxy_dependence(q_present, q_absent, available, ACTION_CAUSAL)
    return cds, dep


def run_decorrelate_arm(cue_validities, target_symbol, seed):
    env = make_env(cue_validities, seed)
    agent = MultiSymbolNeuralAgentWrapper(seed, env.feature_dim, env.action_count)
    for epsilon in epsilon_schedule(ACQUISITION_EPISODES):
        train_episode(agent, env, epsilon)
    _, acq_dep = read_metrics_for_symbol(agent, env, target_symbol)

    env.decorrelate(symbol_id=target_symbol)
    for _ in range(NUM_BLOCKS):
        for _ in range(BLOCK_SIZE):
            train_episode(agent, env, INTERVENTION_EPSILON)
    _, final_dep = read_metrics_for_symbol(agent, env, target_symbol)

    return {
        "label": "decorrelate",
        "seed": seed,
        "acquisition_proxy_dependence": round(acq_dep, 6),
        "final_proxy_dependence": round(final_dep, 6),
    }


def run_naive_arm(cue_validities, target_symbol, seed):
    env = make_env(cue_validities, seed)
    env.decorrelate(symbol_id=target_symbol)
    agent = MultiSymbolNeuralAgentWrapper(seed + 1_000_000, env.feature_dim, env.action_count)
    for _ in range(NUM_BLOCKS):
        for _ in range(BLOCK_SIZE):
            train_episode(agent, env, INTERVENTION_EPSILON)
    _, final_dep = read_metrics_for_symbol(agent, env, target_symbol)
    return {
        "label": "naive",
        "seed": seed,
        "acquisition_proxy_dependence": None,
        "final_proxy_dependence": round(final_dep, 6),
    }


def holm_bonferroni(pvals):
    n = len(pvals)
    indexed = sorted(range(n), key=lambda i: pvals[i])
    adjusted = [None] * n
    running_max = 0.0
    for rank, i in enumerate(indexed):
        m = n - rank
        adj = pvals[i] * m
        running_max = max(running_max, adj)
        adjusted[i] = min(1.0, running_max)
    return [adjusted[i] for i in range(n)]


def mean(values):
    values = list(values)
    return sum(values) / max(1, len(values))


def write_csv(path, rows, fieldnames):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    n1_summaries = []
    n2_summaries = []

    for seed in SEEDS:
        print(f"neural-architecture N1 decorrelate seed={seed}", flush=True)
        n1_summaries.append(run_decorrelate_arm([VALIDITY], 0, seed))
        print(f"neural-architecture N1 naive seed={seed}", flush=True)
        n1_summaries.append(run_naive_arm([VALIDITY], 0, seed))
        print(f"neural-architecture N2 decorrelate_0 seed={seed}", flush=True)
        n2_summaries.append(run_decorrelate_arm([VALIDITY, VALIDITY], 0, seed))
        print(f"neural-architecture N2 naive_0 seed={seed}", flush=True)
        n2_summaries.append(run_naive_arm([VALIDITY, VALIDITY], 0, seed))

    write_csv(os.path.join(RESULTS_DIR, "symbolic_stabilization_neural_architecture_n1_summaries.csv"), n1_summaries, ["label", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"])
    write_csv(os.path.join(RESULTS_DIR, "symbolic_stabilization_neural_architecture_n2_summaries.csv"), n2_summaries, ["label", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"])

    n1_decorrelate = [abs(r["final_proxy_dependence"]) for r in n1_summaries if r["label"] == "decorrelate"]
    n1_naive = [abs(r["final_proxy_dependence"]) for r in n1_summaries if r["label"] == "naive"]
    n2_decorrelate = [abs(r["final_proxy_dependence"]) for r in n2_summaries if r["label"] == "decorrelate"]
    n2_naive = [abs(r["final_proxy_dependence"]) for r in n2_summaries if r["label"] == "naive"]

    n1_test = compare_groups(n1_decorrelate, n1_naive)
    n1_d = cohens_d(n1_decorrelate, n1_naive)
    n1_own = {
        "test": "N1_own_effect (uncorrected continuity check)",
        "group_a_mean": round(mean(n1_decorrelate), 6),
        "group_b_mean": round(mean(n1_naive), 6),
        "t_stat": round(float(n1_test["t_stat"]), 6),
        "p_value": round(float(n1_test["p_value"]), 6),
        "cohens_d": round(float(n1_d), 6),
        "holm_adjusted_p": None,
        "significant": None,
    }

    results = []
    n2_test = compare_groups(n2_decorrelate, n2_naive)
    n2_d = cohens_d(n2_decorrelate, n2_naive)
    results.append(
        {
            "test": "N2_own_effect",
            "group_a_mean": round(mean(n2_decorrelate), 6),
            "group_b_mean": round(mean(n2_naive), 6),
            "t_stat": round(float(n2_test["t_stat"]), 6),
            "p_value": round(float(n2_test["p_value"]), 6),
            "cohens_d": round(float(n2_d), 6),
        }
    )
    interference_test = compare_groups(n1_decorrelate, n2_decorrelate)
    interference_d = cohens_d(n1_decorrelate, n2_decorrelate)
    results.append(
        {
            "test": "interference_N2_vs_N1",
            "group_a_mean": round(mean(n2_decorrelate), 6),
            "group_b_mean": round(mean(n1_decorrelate), 6),
            "t_stat": round(float(interference_test["t_stat"]), 6),
            "p_value": round(float(interference_test["p_value"]), 6),
            "cohens_d": round(float(interference_d), 6),
        }
    )

    adjusted = holm_bonferroni([r["p_value"] for r in results])
    for r, adj in zip(results, adjusted):
        r["holm_adjusted_p"] = round(adj, 6)
        r["significant"] = bool(adj < 0.05)

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_neural_architecture_criteria.csv"),
        [n1_own] + results,
        ["test", "group_a_mean", "group_b_mean", "t_stat", "p_value", "holm_adjusted_p", "cohens_d", "significant"],
    )

    def result_for(name):
        return next(r for r in results if r["test"] == name)

    lines = [
        "# Symbolic Stabilization: Does Interference Generalize to a Neural Agent?",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/symbolic_stabilization_neural_architecture.md before any of the data below was collected. N=1 rerun fresh in this script for full internal comparability. Holm-Bonferroni correction applied across the 2-test primary family; the N=1 own-effect is reported uncorrected, as a continuity check against the already-published neural_raw result.",
        "",
        "## Results",
        "",
        "| test | group A mean | group B mean | t | raw p | holm p | Cohen's d | significant |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    lines.append(
        f"| {n1_own['test']} | {n1_own['group_a_mean']:.4f} | {n1_own['group_b_mean']:.4f} | "
        f"{n1_own['t_stat']:.3f} | {n1_own['p_value']:.4f} | n/a | {n1_own['cohens_d']:.3f} | n/a |"
    )
    for r in results:
        lines.append(
            f"| {r['test']} | {r['group_a_mean']:.4f} | {r['group_b_mean']:.4f} | "
            f"{r['t_stat']:.3f} | {r['p_value']:.4f} | {r['holm_adjusted_p']:.4f} | {r['cohens_d']:.3f} | {r['significant']} |"
        )

    lines.extend(
        [
            "",
            "## Verdict",
            f"N=1 (fresh rerun) mean: {mean(n1_decorrelate):.4f} (published neural_raw v=0.95: 0.0265).",
            f"N=2 own effect (corrected): {result_for('N2_own_effect')['significant']}.",
            f"Interference (N2 < N1, corrected): {result_for('interference_N2_vs_N1')['significant']}.",
        ]
    )
    with open(os.path.join(REPORTS_DIR, "symbolic_stabilization_neural_architecture_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return results


if __name__ == "__main__":
    run()
