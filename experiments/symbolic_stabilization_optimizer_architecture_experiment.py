"""Symbolic Stabilization: Does the Optimizer/Update-Rule Drive
Interference Severity? experiment runner.

Pre-registered design:
docs/symbolic_stabilization_optimizer_architecture.md. Isolates
optimizer algorithm identity (Adam vs. linear_raw's hand-written
SGD-style delta rule) from hyperparameter values, by training a bare
linear model (architecturally identical to hidden_layers=0 from
docs/symbolic_stabilization_hidden_depth_architecture.md) with Adam
using linear_raw's own exact hyperparameter values.

Reuses env/multi_symbol_cue_validity_env.py, metrics/cue_validity.py,
and the generic (architecture-agnostic) make_env/train_episode/
epsilon_schedule/read_metrics_for_symbol helpers from
experiments/symbolic_stabilization_neural_architecture_experiment.py
unchanged, via direct import. Reuses already-committed linear_raw
(N=1: results/cue_validity_proxy_dependence_summaries.csv, N=2:
results/symbolic_stabilization_identity_summaries.csv) and
hidden_layers=0
(results/symbolic_stabilization_hidden_depth_architecture_depth0_*.csv)
data as reference points rather than rerunning either.
"""

import csv
import math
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
from experiments.symbolic_stabilization_neural_architecture_experiment import (
    ACQUISITION_EPISODES,
    BATCH_SIZE,
    INTERVENTION_EPSILON,
    NUM_BLOCKS,
    BLOCK_SIZE,
    SEEDS,
    VALIDITY,
    epsilon_schedule,
    make_env,
    read_metrics_for_symbol,
    train_episode,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")

# linear_raw's own exact hyperparameters (docs/symbolic_stabilization_identity_experiment.md),
# substituted for neural_raw's (lr=1e-3, target_update=200) used by hidden_layers=0.
LR = 0.015
GAMMA = 0.95
REPLAY_SIZE = 8000
TARGET_UPDATE = 50
TRAIN_FREQUENCY = 4

torch.set_num_threads(1)


class LinearQNet(nn.Module):
    """Architecturally identical to hidden_layers=0 in
    docs/symbolic_stabilization_hidden_depth_architecture.md: a bare
    linear map, no nonlinearity at all."""

    def __init__(self, input_dim, action_count):
        super().__init__()
        self.linear = nn.Linear(input_dim, action_count)

    def forward(self, x):
        return self.linear(x)


class LinearAdamMatchedAgentWrapper:
    def __init__(self, seed, feature_dim, action_count):
        torch.manual_seed(seed)
        self.rng = random.Random(seed)
        self.device = torch.device("cpu")
        self.action_count = action_count
        self.online = LinearQNet(feature_dim, action_count).to(self.device)
        self.target = LinearQNet(feature_dim, action_count).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = optim.Adam(self.online.parameters(), lr=LR)
        self.loss_fn = nn.SmoothL1Loss()
        self.replay = deque(maxlen=REPLAY_SIZE)
        self.epsilon = 1.0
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
        if self.env_steps % TRAIN_FREQUENCY != 0 or len(self.replay) < BATCH_SIZE:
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
        if self.env_steps % TARGET_UPDATE == 0:
            self.target.load_state_dict(self.online.state_dict())

    def q_values_for_features(self, features):
        with torch.no_grad():
            x = torch.tensor([features], dtype=torch.float32, device=self.device)
            return self.online(x).cpu().tolist()[0]


def run_decorrelate_arm(cue_validities, target_symbol, seed):
    env = make_env(cue_validities, seed)
    agent = LinearAdamMatchedAgentWrapper(seed, env.feature_dim, env.action_count)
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
    agent = LinearAdamMatchedAgentWrapper(seed + 1_000_000, env.feature_dim, env.action_count)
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


def sem(values):
    n = len(values)
    if n <= 1:
        return 0.0
    m = mean(values)
    var = sum((x - m) ** 2 for x in values) / (n - 1)
    return math.sqrt(var / n)


def difference_in_differences(n1_a, n2_a, n1_b, n2_b):
    """Same manual two-independent-differences z-test methodology as
    experiments/symbolic_stabilization_hidden_depth_architecture_experiment.py.
    Positive did means condition b shows a LARGER drop than condition a."""
    diff_a = mean(n1_a) - mean(n2_a)
    diff_b = mean(n1_b) - mean(n2_b)
    se_diff_a = math.sqrt(sem(n1_a) ** 2 + sem(n2_a) ** 2)
    se_diff_b = math.sqrt(sem(n1_b) ** 2 + sem(n2_b) ** 2)
    did = diff_b - diff_a
    se_did = math.sqrt(se_diff_a ** 2 + se_diff_b ** 2)
    z_stat = did / se_did if se_did > 0 else float("nan")
    p_value = 2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(z_stat) / math.sqrt(2.0))))
    return diff_a, diff_b, z_stat, p_value


def write_csv(path, rows, fieldnames):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def load_depth0(n_group, label):
    path = os.path.join(RESULTS_DIR, f"symbolic_stabilization_hidden_depth_architecture_depth0_{n_group}_summaries.csv")
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [abs(float(r["final_proxy_dependence"])) for r in rows if r["label"] == label]


def load_linear_raw_n1(label):
    path = os.path.join(RESULTS_DIR, "cue_validity_proxy_dependence_summaries.csv")
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [abs(float(r["final_block_proxy_dependence"])) for r in rows if r["agent_type"] == "linear_raw" and r["label"] == f"v{VALIDITY}_{label}"]


def load_linear_raw_n2(label):
    path = os.path.join(RESULTS_DIR, "symbolic_stabilization_identity_summaries.csv")
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [abs(float(r["final_proxy_dependence_target"])) for r in rows if r["label"] == f"{label}_0"]


CHECKPOINT_FIELDNAMES = ["n_group", "label", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"]
CHECKPOINT_PATH = os.path.join(RESULTS_DIR, "symbolic_stabilization_optimizer_architecture_checkpoint.csv")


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
        print(f"optimizer-architecture resuming: {len(done_seeds)}/{len(SEEDS)} seeds already checkpointed", flush=True)

    for seed in SEEDS:
        if seed in done_seeds:
            for row in rows_by_seed[seed]:
                target = n1_summaries if row["n_group"] == "n1" else n2_summaries
                target.append({k: v for k, v in row.items() if k != "n_group"})
            print(f"optimizer-architecture seed={seed} already checkpointed, skipping", flush=True)
            continue

        seed_rows = []
        print(f"optimizer-architecture N1 decorrelate seed={seed}", flush=True)
        r = run_decorrelate_arm([VALIDITY], 0, seed)
        n1_summaries.append(r)
        seed_rows.append({**r, "n_group": "n1"})
        print(f"optimizer-architecture N1 naive seed={seed}", flush=True)
        r = run_naive_arm([VALIDITY], 0, seed)
        n1_summaries.append(r)
        seed_rows.append({**r, "n_group": "n1"})
        print(f"optimizer-architecture N2 decorrelate_0 seed={seed}", flush=True)
        r = run_decorrelate_arm([VALIDITY, VALIDITY], 0, seed)
        n2_summaries.append(r)
        seed_rows.append({**r, "n_group": "n2"})
        print(f"optimizer-architecture N2 naive_0 seed={seed}", flush=True)
        r = run_naive_arm([VALIDITY, VALIDITY], 0, seed)
        n2_summaries.append(r)
        seed_rows.append({**r, "n_group": "n2"})
        append_checkpoint_rows(seed_rows)

    write_csv(os.path.join(RESULTS_DIR, "symbolic_stabilization_optimizer_architecture_n1_summaries.csv"), n1_summaries, ["label", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"])
    write_csv(os.path.join(RESULTS_DIR, "symbolic_stabilization_optimizer_architecture_n2_summaries.csv"), n2_summaries, ["label", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"])

    n1_decorrelate = [abs(r["final_proxy_dependence"]) for r in n1_summaries if r["label"] == "decorrelate"]
    n1_naive = [abs(r["final_proxy_dependence"]) for r in n1_summaries if r["label"] == "naive"]
    n2_decorrelate = [abs(r["final_proxy_dependence"]) for r in n2_summaries if r["label"] == "decorrelate"]
    n2_naive = [abs(r["final_proxy_dependence"]) for r in n2_summaries if r["label"] == "naive"]

    depth0_n1_decorrelate = load_depth0("n1", "decorrelate")
    depth0_n2_decorrelate = load_depth0("n2", "decorrelate")
    depth0_n2_naive = load_depth0("n2", "naive")
    linear_raw_n1_decorrelate = load_linear_raw_n1("decorrelate")
    linear_raw_n2_decorrelate = load_linear_raw_n2("decorrelate")

    # Secondary, uncorrected checks.
    uncorrected = []
    sanity_test = compare_groups(n2_naive, depth0_n2_naive)
    sanity_d = cohens_d(n2_naive, depth0_n2_naive)
    uncorrected.append({"test": "N2_naive_baseline_sanity_check", "group_a_mean": round(mean(n2_naive), 6), "group_b_mean": round(mean(depth0_n2_naive), 6), "stat": round(float(sanity_test["t_stat"]), 6), "p_value": round(float(sanity_test["p_value"]), 6), "cohens_d": round(float(sanity_d), 6)})

    n1_test = compare_groups(n1_decorrelate, n1_naive)
    n1_d = cohens_d(n1_decorrelate, n1_naive)
    uncorrected.append({"test": "N1_own_effect", "group_a_mean": round(mean(n1_decorrelate), 6), "group_b_mean": round(mean(n1_naive), 6), "stat": round(float(n1_test["t_stat"]), 6), "p_value": round(float(n1_test["p_value"]), 6), "cohens_d": round(float(n1_d), 6)})

    n2_test = compare_groups(n2_decorrelate, n2_naive)
    n2_d = cohens_d(n2_decorrelate, n2_naive)
    uncorrected.append({"test": "N2_own_effect", "group_a_mean": round(mean(n2_decorrelate), 6), "group_b_mean": round(mean(n2_naive), 6), "stat": round(float(n2_test["t_stat"]), 6), "p_value": round(float(n2_test["p_value"]), 6), "cohens_d": round(float(n2_d), 6)})

    interference_test = compare_groups(n2_decorrelate, n1_decorrelate)
    interference_d = cohens_d(n2_decorrelate, n1_decorrelate)
    uncorrected.append({"test": "interference_N2_vs_N1", "group_a_mean": round(mean(n2_decorrelate), 6), "group_b_mean": round(mean(n1_decorrelate), 6), "stat": round(float(interference_test["t_stat"]), 6), "p_value": round(float(interference_test["p_value"]), 6), "cohens_d": round(float(interference_d), 6)})

    # Primary, Holm-corrected family (2 tests).
    results = []
    diff_a1, diff_b1, z1, p1 = difference_in_differences(depth0_n1_decorrelate, depth0_n2_decorrelate, n1_decorrelate, n2_decorrelate)
    results.append({"test": "S12_DiD_vs_hidden_layers0", "group_a_mean": round(diff_a1, 6), "group_b_mean": round(diff_b1, 6), "stat": round(float(z1), 6), "p_value": round(float(p1), 6), "cohens_d": None})
    diff_a2, diff_b2, z2, p2 = difference_in_differences(n1_decorrelate, n2_decorrelate, linear_raw_n1_decorrelate, linear_raw_n2_decorrelate)
    results.append({"test": "S12_DiD_vs_linear_raw", "group_a_mean": round(diff_a2, 6), "group_b_mean": round(diff_b2, 6), "stat": round(float(z2), 6), "p_value": round(float(p2), 6), "cohens_d": None})

    adjusted = holm_bonferroni([r["p_value"] for r in results])
    for r, adj in zip(results, adjusted):
        r["holm_adjusted_p"] = round(adj, 6)
        r["significant"] = bool(adj < 0.05)
    for r in uncorrected:
        r["holm_adjusted_p"] = None
        r["significant"] = None

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_optimizer_architecture_criteria.csv"),
        uncorrected + results,
        ["test", "group_a_mean", "group_b_mean", "stat", "p_value", "holm_adjusted_p", "cohens_d", "significant"],
    )

    def result_for(name):
        return next(r for r in results if r["test"] == name)

    vs_depth0 = result_for("S12_DiD_vs_hidden_layers0")
    vs_linear_raw = result_for("S12_DiD_vs_linear_raw")
    differs_from_depth0 = bool(vs_depth0["significant"])
    differs_from_linear_raw = bool(vs_linear_raw["significant"])

    if differs_from_depth0 and not differs_from_linear_raw:
        reading = "hyperparameter values appear to be the driver (this condition resembles linear_raw, not hidden_layers=0)"
    elif not differs_from_depth0 and differs_from_linear_raw:
        reading = "optimizer algorithm identity appears to be the driver (this condition resembles hidden_layers=0, not linear_raw)"
    elif differs_from_depth0 and differs_from_linear_raw:
        reading = "this condition differs from both references; neither factor alone explains it cleanly"
    else:
        reading = "this condition is indistinguishable from both references; inconclusive given this design"

    ratio = mean(n2_decorrelate) / mean(n1_decorrelate) if mean(n1_decorrelate) else float("nan")

    lines = [
        "# Symbolic Stabilization: Does the Optimizer/Update-Rule Drive Interference Severity?",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/symbolic_stabilization_optimizer_architecture.md before any of the data below was collected. hidden_layers=0 and linear_raw data are reused from already-committed results rather than rerun.",
        "",
        "## Primary family (Holm-corrected)",
        "",
        "| test | group A mean | group B mean | stat | raw p | holm p | significant |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        lines.append(f"| {r['test']} | {r['group_a_mean']:.4f} | {r['group_b_mean']:.4f} | {r['stat']:.3f} | {r['p_value']:.4f} | {r['holm_adjusted_p']:.4f} | {r['significant']} |")

    lines.extend(["", "## Secondary (uncorrected)", "", "| test | group A mean | group B mean | stat | raw p | Cohen's d |", "|---|---:|---:|---:|---:|---:|"])
    for r in uncorrected:
        lines.append(f"| {r['test']} | {r['group_a_mean']:.4f} | {r['group_b_mean']:.4f} | {r['stat']:.3f} | {r['p_value']:.4f} | {r['cohens_d']:.3f} |")

    lines.extend(
        [
            "",
            "## Retention ratios (descriptive)",
            "",
            "| condition | N1 | N2 | retention ratio |",
            "|---|---:|---:|---:|",
            f"| linear_raw (delta rule, lr=0.015, target_update=50) | {mean(linear_raw_n1_decorrelate):.4f} | {mean(linear_raw_n2_decorrelate):.4f} | {mean(linear_raw_n2_decorrelate)/mean(linear_raw_n1_decorrelate):.4f} |",
            f"| Adam, linear_raw hyperparams (this experiment) | {mean(n1_decorrelate):.4f} | {mean(n2_decorrelate):.4f} | {ratio:.4f} |",
            f"| hidden_layers=0 (Adam, neural_raw hyperparams) | {mean(depth0_n1_decorrelate):.4f} | {mean(depth0_n2_decorrelate):.4f} | {mean(depth0_n2_decorrelate)/mean(depth0_n1_decorrelate):.4f} |",
            "",
            "## Verdict",
            f"Differs from hidden_layers=0 (corrected): {differs_from_depth0}.",
            f"Differs from linear_raw (corrected): {differs_from_linear_raw}.",
            f"Reading: {reading}.",
        ]
    )
    with open(os.path.join(REPORTS_DIR, "symbolic_stabilization_optimizer_architecture_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return results


if __name__ == "__main__":
    run()
