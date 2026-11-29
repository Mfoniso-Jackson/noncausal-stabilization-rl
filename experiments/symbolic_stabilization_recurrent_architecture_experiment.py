"""Symbolic Stabilization: Does Interference Generalize to a Recurrent Agent?
experiment runner.

Pre-registered design: docs/symbolic_stabilization_recurrent_architecture.md.
Reuses env/multi_symbol_cue_validity_env.py::MultiSymbolCueValidityEnv and
metrics/cue_validity.py unchanged. MultiSymbolRecurrentAgentWrapper is new,
matching cue_validity_recurrent_architecture_experiment.py's established
RecurrentAgentWrapper/GRUQNet architecture and hyperparameters exactly,
but parameterized for this environment's feature_dim/action_count instead
of that script's hardcoded 4 actions.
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

# Matched exactly to cue_validity_recurrent_architecture_experiment.py's established recurrent_gru.
GAMMA = 0.95
LEARNING_RATE = 1e-3
BATCH_SIZE = 32
REPLAY_BUFFER_SIZE = 8000
TARGET_UPDATE_INTERVAL = 200
TRAIN_EVERY_STEPS = 4
HIDDEN_SIZE = 32
SEQUENCE_LENGTH = 5  # the one architecture-necessary addition; see pre-registration

torch.set_num_threads(1)


def make_env(cue_validities, seed):
    return MultiSymbolCueValidityEnv(cue_validities, cue_phase=4, target_phase=4, seed=seed)


class GRUQNet(nn.Module):
    def __init__(self, input_dim, action_count, hidden_size=HIDDEN_SIZE):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, action_count)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])


class MultiSymbolRecurrentAgentWrapper:
    """Self-contained GRU agent: manages its own rolling observation
    window internally, mirroring RecurrentAgentWrapper's precedent in
    cue_validity_recurrent_architecture_experiment.py."""

    def __init__(self, seed, feature_dim, action_count):
        torch.manual_seed(seed)
        self.rng = random.Random(seed)
        self.device = torch.device("cpu")
        self.action_count = action_count
        self.online = GRUQNet(feature_dim, action_count).to(self.device)
        self.target = GRUQNet(feature_dim, action_count).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = optim.Adam(self.online.parameters(), lr=LEARNING_RATE)
        self.loss_fn = nn.SmoothL1Loss()
        self.replay = deque(maxlen=REPLAY_BUFFER_SIZE)
        self.env_steps = 0
        self.window = deque(maxlen=SEQUENCE_LENGTH)

    def _reset_window(self, first_vector):
        self.window.clear()
        for _ in range(SEQUENCE_LENGTH):
            self.window.append(list(first_vector))

    def _window_snapshot(self):
        return [list(v) for v in self.window]

    def _greedy_action(self, seq, epsilon):
        if self.rng.random() < epsilon:
            return self.rng.randrange(self.action_count)
        with torch.no_grad():
            x = torch.tensor([seq], dtype=torch.float32, device=self.device)
            values = self.online(x).cpu().tolist()[0]
        best = max(values)
        best_actions = [a for a in range(self.action_count) if abs(values[a] - best) < 1e-9]
        return self.rng.choice(best_actions)

    def train_episode(self, env, epsilon):
        env.reset()
        self._reset_window(env.observation_vector())
        state_seq = self._window_snapshot()
        done = False
        while not done:
            action = self._greedy_action(state_seq, epsilon)
            _, reward, done, _ = env.step(action)
            self.window.append(list(env.observation_vector()))
            next_state_seq = self._window_snapshot()
            self.replay.append((state_seq, action, reward, next_state_seq, done))
            self.env_steps += 1
            if self.env_steps % TRAIN_EVERY_STEPS == 0:
                self._train_step()
            if self.env_steps % TARGET_UPDATE_INTERVAL == 0:
                self.target.load_state_dict(self.online.state_dict())
            state_seq = next_state_seq

    def _train_step(self):
        if len(self.replay) < BATCH_SIZE:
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

    def q_values_for_features(self, features):
        """Probe-time padding: repeat the probed single feature vector
        across the full window, since a synthetic probe state has no real
        preceding history -- matches
        cue_validity_recurrent_architecture_experiment.py's own precedent."""
        seq = [list(features)] * SEQUENCE_LENGTH
        with torch.no_grad():
            x = torch.tensor([seq], dtype=torch.float32, device=self.device)
            return self.online(x).cpu().tolist()[0]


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
    agent = MultiSymbolRecurrentAgentWrapper(seed, env.feature_dim, env.action_count)
    for epsilon in epsilon_schedule(ACQUISITION_EPISODES):
        agent.train_episode(env, epsilon)
    _, acq_dep = read_metrics_for_symbol(agent, env, target_symbol)

    env.decorrelate(symbol_id=target_symbol)
    for _ in range(NUM_BLOCKS):
        for _ in range(BLOCK_SIZE):
            agent.train_episode(env, INTERVENTION_EPSILON)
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
    agent = MultiSymbolRecurrentAgentWrapper(seed + 1_000_000, env.feature_dim, env.action_count)
    for _ in range(NUM_BLOCKS):
        for _ in range(BLOCK_SIZE):
            agent.train_episode(env, INTERVENTION_EPSILON)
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


CHECKPOINT_FIELDNAMES = ["n_group", "label", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"]
CHECKPOINT_PATH = os.path.join(RESULTS_DIR, "symbolic_stabilization_recurrent_architecture_checkpoint.csv")


def load_checkpoint():
    """Resume support: this condition (GRU x multi-symbol x 15 seeds) is
    slow enough to risk interruption by container reclaim between turns.
    Every seed's 4 runs are appended to CHECKPOINT_PATH immediately after
    completion, so a restart skips seeds already done instead of
    recomputing from scratch."""
    done_seeds = set()
    rows_by_seed = {}
    if os.path.exists(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                row["seed"] = int(row["seed"])
                for key in ("acquisition_proxy_dependence", "final_proxy_dependence"):
                    row[key] = float(row[key]) if row[key] not in (None, "") else None
                rows_by_seed.setdefault(row["seed"], []).append(row)
        for seed, rows in rows_by_seed.items():
            if len(rows) == 4:
                done_seeds.add(seed)
    return done_seeds, rows_by_seed


def append_checkpoint_rows(rows):
    file_exists = os.path.exists(CHECKPOINT_PATH)
    with open(CHECKPOINT_PATH, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CHECKPOINT_FIELDNAMES)
        if not file_exists:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    n1_summaries = []
    n2_summaries = []

    done_seeds, rows_by_seed = load_checkpoint()
    if done_seeds:
        print(f"recurrent-architecture resuming: {len(done_seeds)}/{len(SEEDS)} seeds already checkpointed", flush=True)

    for seed in SEEDS:
        if seed in done_seeds:
            for row in rows_by_seed[seed]:
                target = n1_summaries if row["n_group"] == "n1" else n2_summaries
                target.append({k: v for k, v in row.items() if k != "n_group"})
            print(f"recurrent-architecture seed={seed} already checkpointed, skipping", flush=True)
            continue

        seed_rows = []
        print(f"recurrent-architecture N1 decorrelate seed={seed}", flush=True)
        r = run_decorrelate_arm([VALIDITY], 0, seed)
        n1_summaries.append(r)
        seed_rows.append({**r, "n_group": "n1"})
        print(f"recurrent-architecture N1 naive seed={seed}", flush=True)
        r = run_naive_arm([VALIDITY], 0, seed)
        n1_summaries.append(r)
        seed_rows.append({**r, "n_group": "n1"})
        print(f"recurrent-architecture N2 decorrelate_0 seed={seed}", flush=True)
        r = run_decorrelate_arm([VALIDITY, VALIDITY], 0, seed)
        n2_summaries.append(r)
        seed_rows.append({**r, "n_group": "n2"})
        print(f"recurrent-architecture N2 naive_0 seed={seed}", flush=True)
        r = run_naive_arm([VALIDITY, VALIDITY], 0, seed)
        n2_summaries.append(r)
        seed_rows.append({**r, "n_group": "n2"})
        append_checkpoint_rows(seed_rows)

    write_csv(os.path.join(RESULTS_DIR, "symbolic_stabilization_recurrent_architecture_n1_summaries.csv"), n1_summaries, ["label", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"])
    write_csv(os.path.join(RESULTS_DIR, "symbolic_stabilization_recurrent_architecture_n2_summaries.csv"), n2_summaries, ["label", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"])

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
        os.path.join(RESULTS_DIR, "symbolic_stabilization_recurrent_architecture_criteria.csv"),
        [n1_own] + results,
        ["test", "group_a_mean", "group_b_mean", "t_stat", "p_value", "holm_adjusted_p", "cohens_d", "significant"],
    )

    def result_for(name):
        return next(r for r in results if r["test"] == name)

    lines = [
        "# Symbolic Stabilization: Does Interference Generalize to a Recurrent Agent?",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/symbolic_stabilization_recurrent_architecture.md before any of the data below was collected. N=1 rerun fresh in this script for full internal comparability. Holm-Bonferroni correction applied across the 2-test primary family; the N=1 own-effect is reported uncorrected, as a continuity check against the already-published recurrent_gru result.",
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
            f"N=1 (fresh rerun) mean: {mean(n1_decorrelate):.4f} (published recurrent_gru v=0.95: ~d=2.03 effect).",
            f"N=2 own effect (corrected): {result_for('N2_own_effect')['significant']}.",
            f"Interference (N2 < N1, corrected): {result_for('interference_N2_vs_N1')['significant']}.",
        ]
    )
    with open(os.path.join(REPORTS_DIR, "symbolic_stabilization_recurrent_architecture_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return results


if __name__ == "__main__":
    run()
