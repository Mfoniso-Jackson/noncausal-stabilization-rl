"""Symbolic Stabilization: Does Hidden-Layer Depth Drive Interference
Severity? experiment runner.

Pre-registered design:
docs/symbolic_stabilization_hidden_depth_architecture.md. Isolates
hidden-layer depth as the sole varying factor behind the cross-
architecture retention-ratio pattern noticed in
docs/symbolic_stabilization_experts_architecture.md, holding the
optimizer, every other hyperparameter, and the flat input
representation fixed at neural_raw's own established values.

Reuses env/multi_symbol_cue_validity_env.py, metrics/cue_validity.py,
and the generic (architecture-agnostic) make_env/train_episode/
epsilon_schedule/read_metrics_for_symbol helpers and every hyperparameter
from
experiments/symbolic_stabilization_neural_architecture_experiment.py
unchanged, via direct import. hidden_layers=2 is architecturally
identical to that module's MLPQNet; its data is reused directly rather
than rerun (see the pre-registration for the exact correspondence).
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
    GAMMA,
    HIDDEN_SIZE,
    INTERVENTION_EPSILON,
    LEARNING_RATE,
    NUM_BLOCKS,
    BLOCK_SIZE,
    REPLAY_BUFFER_SIZE,
    SEEDS,
    TARGET_UPDATE_INTERVAL,
    TRAIN_EVERY_STEPS,
    VALIDITY,
    epsilon_schedule,
    make_env,
    read_metrics_for_symbol,
    train_episode,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")

torch.set_num_threads(1)


class MLPDepthQNet(nn.Module):
    """hidden_layers=0 is a bare linear map (no nonlinearity at all);
    hidden_layers=1/2 insert one/two Linear+ReLU blocks of width
    hidden_size before the final linear output. hidden_layers=2 is
    architecturally identical to
    symbolic_stabilization_neural_architecture_experiment.py::MLPQNet."""

    def __init__(self, input_dim, action_count, hidden_layers, hidden_size=HIDDEN_SIZE):
        super().__init__()
        layers = []
        in_dim = input_dim
        for _ in range(hidden_layers):
            layers.append(nn.Linear(in_dim, hidden_size))
            layers.append(nn.ReLU())
            in_dim = hidden_size
        layers.append(nn.Linear(in_dim, action_count))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class MLPDepthAgentWrapper:
    def __init__(self, seed, feature_dim, action_count, hidden_layers):
        torch.manual_seed(seed)
        self.rng = random.Random(seed)
        self.device = torch.device("cpu")
        self.action_count = action_count
        self.online = MLPDepthQNet(feature_dim, action_count, hidden_layers).to(self.device)
        self.target = MLPDepthQNet(feature_dim, action_count, hidden_layers).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = optim.Adam(self.online.parameters(), lr=LEARNING_RATE)
        self.loss_fn = nn.SmoothL1Loss()
        self.replay = deque(maxlen=REPLAY_BUFFER_SIZE)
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


def run_decorrelate_arm(hidden_layers, cue_validities, target_symbol, seed):
    env = make_env(cue_validities, seed)
    agent = MLPDepthAgentWrapper(seed, env.feature_dim, env.action_count, hidden_layers)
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


def run_naive_arm(hidden_layers, cue_validities, target_symbol, seed):
    env = make_env(cue_validities, seed)
    env.decorrelate(symbol_id=target_symbol)
    agent = MLPDepthAgentWrapper(seed + 1_000_000, env.feature_dim, env.action_count, hidden_layers)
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
    experiments/symbolic_stabilization_uncertainty_interference_interaction_experiment.py.
    Tests whether the (N1 - N2) drop differs between condition b and
    condition a: positive did means condition b shows a LARGER drop."""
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


def load_neural_raw(n_group, label):
    path = os.path.join(RESULTS_DIR, f"symbolic_stabilization_neural_architecture_{n_group}_summaries.csv")
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [abs(float(r["final_proxy_dependence"])) for r in rows if r["label"] == label]


CHECKPOINT_FIELDNAMES = ["hidden_layers", "n_group", "label", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"]
CHECKPOINT_PATH = os.path.join(RESULTS_DIR, "symbolic_stabilization_hidden_depth_architecture_checkpoint.csv")
DEPTHS = [0, 1]  # depth=2 is reused from already-committed neural_raw data


def load_checkpoint():
    done = set()
    rows_by_key = {}
    if os.path.exists(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                row["hidden_layers"] = int(row["hidden_layers"])
                row["seed"] = int(row["seed"])
                for key in ("acquisition_proxy_dependence", "final_proxy_dependence"):
                    row[key] = float(row[key]) if row[key] not in (None, "") else None
                rows_by_key.setdefault((row["hidden_layers"], row["seed"]), []).append(row)
        for key, rows in rows_by_key.items():
            if len(rows) == 4:
                done.add(key)
    return done, rows_by_key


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
    n1_summaries = {depth: [] for depth in DEPTHS}
    n2_summaries = {depth: [] for depth in DEPTHS}

    done, rows_by_key = load_checkpoint()
    if done:
        print(f"hidden-depth resuming: {len(done)}/{len(DEPTHS) * len(SEEDS)} (depth,seed) pairs already checkpointed", flush=True)

    for depth in DEPTHS:
        for seed in SEEDS:
            key = (depth, seed)
            if key in done:
                for row in rows_by_key[key]:
                    target = n1_summaries[depth] if row["n_group"] == "n1" else n2_summaries[depth]
                    target.append({k: v for k, v in row.items() if k not in ("n_group", "hidden_layers")})
                print(f"hidden-depth depth={depth} seed={seed} already checkpointed, skipping", flush=True)
                continue

            seed_rows = []
            print(f"hidden-depth depth={depth} N1 decorrelate seed={seed}", flush=True)
            r = run_decorrelate_arm(depth, [VALIDITY], 0, seed)
            n1_summaries[depth].append(r)
            seed_rows.append({**r, "n_group": "n1", "hidden_layers": depth})
            print(f"hidden-depth depth={depth} N1 naive seed={seed}", flush=True)
            r = run_naive_arm(depth, [VALIDITY], 0, seed)
            n1_summaries[depth].append(r)
            seed_rows.append({**r, "n_group": "n1", "hidden_layers": depth})
            print(f"hidden-depth depth={depth} N2 decorrelate_0 seed={seed}", flush=True)
            r = run_decorrelate_arm(depth, [VALIDITY, VALIDITY], 0, seed)
            n2_summaries[depth].append(r)
            seed_rows.append({**r, "n_group": "n2", "hidden_layers": depth})
            print(f"hidden-depth depth={depth} N2 naive_0 seed={seed}", flush=True)
            r = run_naive_arm(depth, [VALIDITY, VALIDITY], 0, seed)
            n2_summaries[depth].append(r)
            seed_rows.append({**r, "n_group": "n2", "hidden_layers": depth})
            append_checkpoint_rows(seed_rows)

    for depth in DEPTHS:
        write_csv(os.path.join(RESULTS_DIR, f"symbolic_stabilization_hidden_depth_architecture_depth{depth}_n1_summaries.csv"), n1_summaries[depth], ["label", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"])
        write_csv(os.path.join(RESULTS_DIR, f"symbolic_stabilization_hidden_depth_architecture_depth{depth}_n2_summaries.csv"), n2_summaries[depth], ["label", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"])

    def vals(depth, n_group, label):
        source = n1_summaries[depth] if n_group == "n1" else n2_summaries[depth]
        return [abs(r["final_proxy_dependence"]) for r in source if r["label"] == label]

    depth0_n1_decorrelate, depth0_n1_naive = vals(0, "n1", "decorrelate"), vals(0, "n1", "naive")
    depth0_n2_decorrelate, depth0_n2_naive = vals(0, "n2", "decorrelate"), vals(0, "n2", "naive")
    depth1_n1_decorrelate, depth1_n1_naive = vals(1, "n1", "decorrelate"), vals(1, "n1", "naive")
    depth1_n2_decorrelate, depth1_n2_naive = vals(1, "n2", "decorrelate"), vals(1, "n2", "naive")
    depth2_n1_decorrelate = load_neural_raw("n1", "decorrelate")
    depth2_n2_decorrelate = load_neural_raw("n2", "decorrelate")

    # Uncorrected manipulation/continuity checks.
    uncorrected = []
    for name, dec, nai in [
        ("depth0_N1_own_effect", depth0_n1_decorrelate, depth0_n1_naive),
        ("depth1_N1_own_effect", depth1_n1_decorrelate, depth1_n1_naive),
    ]:
        test = compare_groups(dec, nai)
        d = cohens_d(dec, nai)
        uncorrected.append({"test": name, "group_a_mean": round(mean(dec), 6), "group_b_mean": round(mean(nai), 6), "stat": round(float(test["t_stat"]), 6), "p_value": round(float(test["p_value"]), 6), "cohens_d": round(float(d), 6)})
    for name, n2, n1 in [
        ("depth0_interference_N2_vs_N1", depth0_n2_decorrelate, depth0_n1_decorrelate),
        ("depth1_interference_N2_vs_N1", depth1_n2_decorrelate, depth1_n1_decorrelate),
    ]:
        test = compare_groups(n2, n1)
        d = cohens_d(n2, n1)
        uncorrected.append({"test": name, "group_a_mean": round(mean(n2), 6), "group_b_mean": round(mean(n1), 6), "stat": round(float(test["t_stat"]), 6), "p_value": round(float(test["p_value"]), 6), "cohens_d": round(float(d), 6)})

    # Exploratory DiD steps (0 vs 1, 1 vs 2), uncorrected.
    diff_a, diff_b, z, p = difference_in_differences(depth0_n1_decorrelate, depth0_n2_decorrelate, depth1_n1_decorrelate, depth1_n2_decorrelate)
    uncorrected.append({"test": "DiD_depth0_vs_depth1 (exploratory)", "group_a_mean": round(diff_a, 6), "group_b_mean": round(diff_b, 6), "stat": round(float(z), 6), "p_value": round(float(p), 6), "cohens_d": None})
    diff_a2, diff_b2, z2, p2 = difference_in_differences(depth1_n1_decorrelate, depth1_n2_decorrelate, depth2_n1_decorrelate, depth2_n2_decorrelate)
    uncorrected.append({"test": "DiD_depth1_vs_depth2 (exploratory)", "group_a_mean": round(diff_a2, 6), "group_b_mean": round(diff_b2, 6), "stat": round(float(z2), 6), "p_value": round(float(p2), 6), "cohens_d": None})

    # Primary, Holm-corrected family (3 tests).
    results = []
    t2 = compare_groups(depth0_n2_decorrelate, depth0_n2_naive)
    d2 = cohens_d(depth0_n2_decorrelate, depth0_n2_naive)
    results.append({"test": "depth0_N2_own_effect", "group_a_mean": round(mean(depth0_n2_decorrelate), 6), "group_b_mean": round(mean(depth0_n2_naive), 6), "stat": round(float(t2["t_stat"]), 6), "p_value": round(float(t2["p_value"]), 6), "cohens_d": round(float(d2), 6)})
    t3 = compare_groups(depth1_n2_decorrelate, depth1_n2_naive)
    d3 = cohens_d(depth1_n2_decorrelate, depth1_n2_naive)
    results.append({"test": "depth1_N2_own_effect", "group_a_mean": round(mean(depth1_n2_decorrelate), 6), "group_b_mean": round(mean(depth1_n2_naive), 6), "stat": round(float(t3["t_stat"]), 6), "p_value": round(float(t3["p_value"]), 6), "cohens_d": round(float(d3), 6)})
    diff_a3, diff_b3, z3, p3 = difference_in_differences(depth0_n1_decorrelate, depth0_n2_decorrelate, depth2_n1_decorrelate, depth2_n2_decorrelate)
    results.append({"test": "S11_DiD_depth0_vs_depth2", "group_a_mean": round(diff_a3, 6), "group_b_mean": round(diff_b3, 6), "stat": round(float(z3), 6), "p_value": round(float(p3), 6), "cohens_d": None})

    adjusted = holm_bonferroni([r["p_value"] for r in results])
    for r, adj in zip(results, adjusted):
        r["holm_adjusted_p"] = round(adj, 6)
        r["significant"] = bool(adj < 0.05)
    for r in uncorrected:
        r["holm_adjusted_p"] = None
        r["significant"] = None

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_hidden_depth_architecture_criteria.csv"),
        uncorrected + results,
        ["test", "group_a_mean", "group_b_mean", "stat", "p_value", "holm_adjusted_p", "cohens_d", "significant"],
    )

    def result_for(name):
        return next(r for r in results if r["test"] == name)

    s11_result = result_for("S11_DiD_depth0_vs_depth2")
    s11_supports = bool(s11_result["significant"] and s11_result["group_b_mean"] > s11_result["group_a_mean"])

    ratios = {
        0: mean(depth0_n2_decorrelate) / mean(depth0_n1_decorrelate) if mean(depth0_n1_decorrelate) else float("nan"),
        1: mean(depth1_n2_decorrelate) / mean(depth1_n1_decorrelate) if mean(depth1_n1_decorrelate) else float("nan"),
        2: mean(depth2_n2_decorrelate) / mean(depth2_n1_decorrelate) if mean(depth2_n1_decorrelate) else float("nan"),
    }

    lines = [
        "# Symbolic Stabilization: Does Hidden-Layer Depth Drive Interference Severity?",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/symbolic_stabilization_hidden_depth_architecture.md before any of the data below was collected. hidden_layers=2 is reused from already-committed neural_raw data (architecturally identical). Holm-Bonferroni correction applied across the 3-test primary family; all other tests reported uncorrected as manipulation/exploratory checks.",
        "",
        "## Primary family (Holm-corrected)",
        "",
        "| test | group A mean | group B mean | stat | raw p | holm p | Cohen's d | significant |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        d_str = f"{r['cohens_d']:.3f}" if r["cohens_d"] is not None else "n/a"
        lines.append(f"| {r['test']} | {r['group_a_mean']:.4f} | {r['group_b_mean']:.4f} | {r['stat']:.3f} | {r['p_value']:.4f} | {r['holm_adjusted_p']:.4f} | {d_str} | {r['significant']} |")

    lines.extend(["", "## Secondary / exploratory (uncorrected)", "", "| test | group A mean | group B mean | stat | raw p | Cohen's d |", "|---|---:|---:|---:|---:|---:|"])
    for r in uncorrected:
        d_str = f"{r['cohens_d']:.3f}" if r["cohens_d"] is not None else "n/a"
        lines.append(f"| {r['test']} | {r['group_a_mean']:.4f} | {r['group_b_mean']:.4f} | {r['stat']:.3f} | {r['p_value']:.4f} | {d_str} |")

    lines.extend(
        [
            "",
            "## Retention ratios (descriptive)",
            "",
            "| hidden_layers | N1 | N2 | retention ratio |",
            "|---:|---:|---:|---:|",
            f"| 0 | {mean(depth0_n1_decorrelate):.4f} | {mean(depth0_n2_decorrelate):.4f} | {ratios[0]:.4f} |",
            f"| 1 | {mean(depth1_n1_decorrelate):.4f} | {mean(depth1_n2_decorrelate):.4f} | {ratios[1]:.4f} |",
            f"| 2 (reused) | {mean(depth2_n1_decorrelate):.4f} | {mean(depth2_n2_decorrelate):.4f} | {ratios[2]:.4f} |",
            "",
            "## Verdict",
            f"S11 supported (hidden_layers=2 shows a significantly LARGER absolute N1-to-N2 drop than hidden_layers=0, corrected): {s11_supports}.",
        ]
    )
    with open(os.path.join(REPORTS_DIR, "symbolic_stabilization_hidden_depth_architecture_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return results


if __name__ == "__main__":
    run()
