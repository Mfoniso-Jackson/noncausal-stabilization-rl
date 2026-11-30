"""Symbolic Stabilization: Explicit Per-Symbol Representation, Take 2
(Independent Experts) experiment runner.

Pre-registered design: docs/symbolic_stabilization_experts_architecture.md.
Direct response to the diagnostic addendum in
docs/symbolic_stabilization_attention_architecture.md, which found that
the first attempt's N=2 naive-baseline inflation was caused by its
per-symbol embedding being weight-tied across symbols, not by
self-attention. This design gives each symbol a completely independent
(non-weight-shared) sub-network, combined only by summation (no learned
gate, to avoid introducing a second shared/trainable component).

Reuses env/multi_symbol_cue_validity_env.py, metrics/cue_validity.py,
and the generic (architecture-agnostic) tokenize/make_env/train_episode/
epsilon_schedule/read_metrics_for_symbol helpers from
experiments/symbolic_stabilization_attention_architecture_experiment.py
unchanged, via direct import, to avoid re-duplicating fragile pipeline
code across scripts.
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
from experiments.symbolic_stabilization_attention_architecture_experiment import (
    BATCH_SIZE,
    GAMMA,
    HIDDEN_SIZE,
    INTERVENTION_EPSILON,
    LEARNING_RATE,
    NUM_BLOCKS,
    BLOCK_SIZE,
    ACQUISITION_EPISODES,
    REPLAY_BUFFER_SIZE,
    SEEDS,
    TARGET_UPDATE_INTERVAL,
    TOKEN_DIM,
    TRAIN_EVERY_STEPS,
    VALIDITY,
    epsilon_schedule,
    make_env,
    read_metrics_for_symbol,
    tokenize,
    train_episode,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")

torch.set_num_threads(1)


class PerSymbolExpert(nn.Module):
    """One symbol's fully independent sub-network. No parameters are
    shared with any other symbol's expert -- the direct fix for the
    weight-tying confound diagnosed in the attention architecture."""

    def __init__(self, hidden_size=HIDDEN_SIZE):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(TOKEN_DIM, hidden_size), nn.ReLU())

    def forward(self, token):
        return self.net(token)


class ExpertsQNet(nn.Module):
    def __init__(self, num_symbols, action_count, hidden_size=HIDDEN_SIZE):
        super().__init__()
        self.num_symbols = num_symbols
        self.experts = nn.ModuleList([PerSymbolExpert(hidden_size) for _ in range(num_symbols)])
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_count),
        )

    def forward(self, tokens):
        # tokens: (batch, num_symbols, TOKEN_DIM)
        outputs = [self.experts[i](tokens[:, i, :]) for i in range(self.num_symbols)]
        summed = torch.stack(outputs, dim=0).sum(dim=0)  # plain summation, no trainable combination
        return self.head(summed)


class MultiSymbolExpertsAgentWrapper:
    def __init__(self, seed, num_symbols, action_count):
        torch.manual_seed(seed)
        self.rng = random.Random(seed)
        self.device = torch.device("cpu")
        self.num_symbols = num_symbols
        self.action_count = action_count
        self.online = ExpertsQNet(num_symbols, action_count).to(self.device)
        self.target = ExpertsQNet(num_symbols, action_count).to(self.device)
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


def run_decorrelate_arm(cue_validities, target_symbol, seed):
    env = make_env(cue_validities, seed)
    agent = MultiSymbolExpertsAgentWrapper(seed, env.num_symbols, env.action_count)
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
    agent = MultiSymbolExpertsAgentWrapper(seed + 1_000_000, env.num_symbols, env.action_count)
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


def load_neural_raw_n2(label):
    path = os.path.join(RESULTS_DIR, "symbolic_stabilization_neural_architecture_n2_summaries.csv")
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [abs(float(r["final_proxy_dependence"])) for r in rows if r["label"] == label]


CHECKPOINT_FIELDNAMES = ["n_group", "label", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"]
CHECKPOINT_PATH = os.path.join(RESULTS_DIR, "symbolic_stabilization_experts_architecture_checkpoint.csv")


def load_checkpoint():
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
        print(f"experts-architecture resuming: {len(done_seeds)}/{len(SEEDS)} seeds already checkpointed", flush=True)

    for seed in SEEDS:
        if seed in done_seeds:
            for row in rows_by_seed[seed]:
                target = n1_summaries if row["n_group"] == "n1" else n2_summaries
                target.append({k: v for k, v in row.items() if k != "n_group"})
            print(f"experts-architecture seed={seed} already checkpointed, skipping", flush=True)
            continue

        seed_rows = []
        print(f"experts-architecture N1 decorrelate seed={seed}", flush=True)
        r = run_decorrelate_arm([VALIDITY], 0, seed)
        n1_summaries.append(r)
        seed_rows.append({**r, "n_group": "n1"})
        print(f"experts-architecture N1 naive seed={seed}", flush=True)
        r = run_naive_arm([VALIDITY], 0, seed)
        n1_summaries.append(r)
        seed_rows.append({**r, "n_group": "n1"})
        print(f"experts-architecture N2 decorrelate_0 seed={seed}", flush=True)
        r = run_decorrelate_arm([VALIDITY, VALIDITY], 0, seed)
        n2_summaries.append(r)
        seed_rows.append({**r, "n_group": "n2"})
        print(f"experts-architecture N2 naive_0 seed={seed}", flush=True)
        r = run_naive_arm([VALIDITY, VALIDITY], 0, seed)
        n2_summaries.append(r)
        seed_rows.append({**r, "n_group": "n2"})
        append_checkpoint_rows(seed_rows)

    write_csv(os.path.join(RESULTS_DIR, "symbolic_stabilization_experts_architecture_n1_summaries.csv"), n1_summaries, ["label", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"])
    write_csv(os.path.join(RESULTS_DIR, "symbolic_stabilization_experts_architecture_n2_summaries.csv"), n2_summaries, ["label", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"])

    n1_decorrelate = [abs(r["final_proxy_dependence"]) for r in n1_summaries if r["label"] == "decorrelate"]
    n1_naive = [abs(r["final_proxy_dependence"]) for r in n1_summaries if r["label"] == "naive"]
    n2_decorrelate = [abs(r["final_proxy_dependence"]) for r in n2_summaries if r["label"] == "decorrelate"]
    n2_naive = [abs(r["final_proxy_dependence"]) for r in n2_summaries if r["label"] == "naive"]

    # Criterion 1: N=2 naive-baseline sanity check, checked first, uncorrected.
    neural_raw_n2_naive = load_neural_raw_n2("naive")
    sanity_test = compare_groups(n2_naive, neural_raw_n2_naive)
    sanity_d = cohens_d(n2_naive, neural_raw_n2_naive)
    sanity_check = {
        "test": "N2_naive_baseline_sanity_check (uncorrected, checked first)",
        "group_a_mean": round(mean(n2_naive), 6),
        "group_b_mean": round(mean(neural_raw_n2_naive), 6),
        "t_stat": round(float(sanity_test["t_stat"]), 6),
        "p_value": round(float(sanity_test["p_value"]), 6),
        "cohens_d": round(float(sanity_d), 6),
        "holm_adjusted_p": None,
        "significant": None,
    }
    sanity_clean = bool(sanity_test["p_value"] >= 0.05)

    n1_test = compare_groups(n1_decorrelate, n1_naive)
    n1_d = cohens_d(n1_decorrelate, n1_naive)
    n1_own = {
        "test": "N1_own_effect (uncorrected baseline check, no prior published value for this architecture)",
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
    neural_raw_n2_decorrelate = load_neural_raw_n2("decorrelate")
    s10_test = compare_groups(n2_decorrelate, neural_raw_n2_decorrelate)
    s10_d = cohens_d(n2_decorrelate, neural_raw_n2_decorrelate)
    results.append(
        {
            "test": "S10_experts_N2_vs_neural_raw_N2",
            "group_a_mean": round(mean(n2_decorrelate), 6),
            "group_b_mean": round(mean(neural_raw_n2_decorrelate), 6),
            "t_stat": round(float(s10_test["t_stat"]), 6),
            "p_value": round(float(s10_test["p_value"]), 6),
            "cohens_d": round(float(s10_d), 6),
        }
    )

    adjusted = holm_bonferroni([r["p_value"] for r in results])
    for r, adj in zip(results, adjusted):
        r["holm_adjusted_p"] = round(adj, 6)
        r["significant"] = bool(adj < 0.05)

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_experts_architecture_criteria.csv"),
        [sanity_check, n1_own] + results,
        ["test", "group_a_mean", "group_b_mean", "t_stat", "p_value", "holm_adjusted_p", "cohens_d", "significant"],
    )

    def result_for(name):
        return next(r for r in results if r["test"] == name)

    s10_result = result_for("S10_experts_N2_vs_neural_raw_N2")
    s10_supports = bool(s10_result["significant"] and s10_result["group_a_mean"] > s10_result["group_b_mean"])

    lines = [
        "# Symbolic Stabilization: Explicit Per-Symbol Representation, Take 2 (Independent Experts)",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/symbolic_stabilization_experts_architecture.md before any of the data below was collected. The N=2 naive-baseline sanity check is a first-class, pre-registered criterion this time (checked first), given what the attention architecture's diagnostic found.",
        "",
        "## Results",
        "",
        "| test | group A mean | group B mean | t | raw p | holm p | Cohen's d | significant |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for item in [sanity_check, n1_own]:
        lines.append(
            f"| {item['test']} | {item['group_a_mean']:.4f} | {item['group_b_mean']:.4f} | "
            f"{item['t_stat']:.3f} | {item['p_value']:.4f} | n/a | {item['cohens_d']:.3f} | n/a |"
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
            f"N=2 naive-baseline sanity check passed (clean, not inflated): {sanity_clean}.",
            f"N=1 (fresh rerun) mean: {mean(n1_decorrelate):.4f} (new architecture, no prior published value).",
            f"N=2 own effect (corrected): {result_for('N2_own_effect')['significant']}.",
            f"Interference (N2 < N1, corrected): {result_for('interference_N2_vs_N1')['significant']}.",
            f"S10 supported (experts N2 significantly LARGER than neural_raw N2, corrected): {s10_supports}.",
        ]
    )
    with open(os.path.join(REPORTS_DIR, "symbolic_stabilization_experts_architecture_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return results


if __name__ == "__main__":
    run()
