"""Symbolic Stabilization: Is Momentum's Effect on Retention Graded or a
Step Function? (S15) experiment runner.

Pre-registered design:
docs/symbolic_stabilization_momentum_sweep_architecture.md. Isolates
SGD's own momentum parameter (0.5, 0.9) from Adam's full adaptive
machinery (momentum + per-parameter normalization), each level
independently calibrated by the same procedure as every prior
experiment in this chain. momentum=0 and the Adam-calibrated reference
are reused from already-committed data rather than rerun.

Reuses env/multi_symbol_cue_validity_env.py, metrics/cue_validity.py,
and the generic (architecture-agnostic) make_env/train_episode/
epsilon_schedule/read_metrics_for_symbol helpers from
experiments/symbolic_stabilization_neural_architecture_experiment.py
unchanged, via direct import, plus the same reference-data loaders and
difference-in-differences methodology as
experiments/symbolic_stabilization_optimizer_architecture_experiment.py.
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
from experiments.symbolic_stabilization_optimizer_architecture_experiment import (
    load_linear_raw_n1,
    load_linear_raw_n2,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")

GAMMA = 0.95
REPLAY_SIZE = 8000
TARGET_UPDATE = 50
TRAIN_FREQUENCY = 4
TARGET_FINAL_MAGNITUDE = 0.1099  # linear_raw's own N=1 final |proxy_dependence|

MOMENTUM_LEVELS = [0.5, 0.9]
CALIBRATION_GRIDS = {
    0.5: [0.001, 0.003, 0.01, 0.03, 0.1],
    0.9: [0.0003, 0.001, 0.003, 0.01, 0.03],
}
CALIBRATION_SEEDS = list(range(5))

torch.set_num_threads(1)


class LinearQNet(nn.Module):
    def __init__(self, input_dim, action_count):
        super().__init__()
        self.linear = nn.Linear(input_dim, action_count)

    def forward(self, x):
        return self.linear(x)


class LinearSGDMomentumAgentWrapper:
    """Identical to LinearSGDAgentWrapper
    (symbolic_stabilization_sgd_calibration_architecture_experiment.py)
    except torch.optim.SGD now takes a nonzero momentum parameter --
    the only change under test, isolated from Adam's additional
    per-parameter adaptive normalization."""

    def __init__(self, seed, feature_dim, action_count, lr, momentum):
        torch.manual_seed(seed)
        self.rng = random.Random(seed)
        self.device = torch.device("cpu")
        self.action_count = action_count
        self.online = LinearQNet(feature_dim, action_count).to(self.device)
        self.target = LinearQNet(feature_dim, action_count).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = optim.SGD(self.online.parameters(), lr=lr, momentum=momentum)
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


def run_decorrelate_arm(momentum, lr, cue_validities, target_symbol, seed):
    env = make_env(cue_validities, seed)
    agent = LinearSGDMomentumAgentWrapper(seed, env.feature_dim, env.action_count, lr, momentum)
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


def run_naive_arm(momentum, lr, cue_validities, target_symbol, seed):
    env = make_env(cue_validities, seed)
    env.decorrelate(symbol_id=target_symbol)
    agent = LinearSGDMomentumAgentWrapper(seed + 1_000_000, env.feature_dim, env.action_count, lr, momentum)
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
    diff_a = mean(n1_a) - mean(n2_a)
    diff_b = mean(n1_b) - mean(n2_b)
    se_diff_a = math.sqrt(sem(n1_a) ** 2 + sem(n2_a) ** 2)
    se_diff_b = math.sqrt(sem(n1_b) ** 2 + sem(n2_b) ** 2)
    did = diff_b - diff_a
    se_did = math.sqrt(se_diff_a ** 2 + se_diff_b ** 2)
    z_stat = did / se_did if se_did > 0 else float("nan")
    p_value = 2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(z_stat) / math.sqrt(2.0))))
    return diff_a, diff_b, z_stat, p_value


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


def write_csv(path, rows, fieldnames):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def load_momentum0(n_group, label):
    path = os.path.join(RESULTS_DIR, f"symbolic_stabilization_sgd_calibration_{n_group}_summaries.csv")
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [abs(float(r["final_proxy_dependence"])) for r in rows if r["label"] == label]


def load_adam_calibrated(n_group, label):
    path = os.path.join(RESULTS_DIR, f"symbolic_stabilization_lr_calibration_{n_group}_summaries.csv")
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [abs(float(r["final_proxy_dependence"])) for r in rows if r["label"] == label]


def sweep_checkpoint_path(momentum):
    return os.path.join(RESULTS_DIR, f"symbolic_stabilization_momentum_sweep_m{momentum}_sweep_checkpoint.csv")


def main_checkpoint_path(momentum):
    return os.path.join(RESULTS_DIR, f"symbolic_stabilization_momentum_sweep_m{momentum}_checkpoint.csv")


def load_sweep_checkpoint(momentum):
    done = set()
    rows_by_key = {}
    path = sweep_checkpoint_path(momentum)
    if os.path.exists(path):
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                lr, seed = float(row["lr"]), int(row["seed"])
                rows_by_key[(lr, seed)] = float(row["final_proxy_dependence"])
                done.add((lr, seed))
    return done, rows_by_key


def append_sweep_row(momentum, lr, seed, final_proxy_dependence):
    path = sweep_checkpoint_path(momentum)
    file_exists = os.path.exists(path)
    with open(path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["lr", "seed", "final_proxy_dependence"])
        if not file_exists:
            writer.writeheader()
        writer.writerow({"lr": lr, "seed": seed, "final_proxy_dependence": round(final_proxy_dependence, 6)})


def run_calibration_sweep(momentum):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    grid = CALIBRATION_GRIDS[momentum]
    done, rows_by_key = load_sweep_checkpoint(momentum)
    for lr in grid:
        for seed in CALIBRATION_SEEDS:
            if (lr, seed) in done:
                print(f"momentum-sweep m={momentum} lr={lr} seed={seed} already checkpointed, skipping", flush=True)
                continue
            print(f"momentum-sweep m={momentum} lr={lr} seed={seed}", flush=True)
            r = run_decorrelate_arm(momentum, lr, [VALIDITY], 0, seed)
            append_sweep_row(momentum, lr, seed, abs(r["final_proxy_dependence"]))

    done, rows_by_key = load_sweep_checkpoint(momentum)
    means = {}
    for lr in grid:
        vals = [rows_by_key[(lr, s)] for s in CALIBRATION_SEEDS]
        means[lr] = mean(vals)

    best_lr = min(sorted(means.keys()), key=lambda lr: abs(means[lr] - TARGET_FINAL_MAGNITUDE))
    write_csv(
        os.path.join(RESULTS_DIR, f"symbolic_stabilization_momentum_sweep_m{momentum}_sweep_summary.csv"),
        [{"lr": lr, "mean_final_proxy_dependence": round(m, 6), "abs_distance_from_target": round(abs(m - TARGET_FINAL_MAGNITUDE), 6)} for lr, m in sorted(means.items())],
        ["lr", "mean_final_proxy_dependence", "abs_distance_from_target"],
    )
    return best_lr, means


CHECKPOINT_FIELDNAMES = ["n_group", "label", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"]


def load_main_checkpoint(momentum):
    done_seeds = set()
    rows_by_seed = {}
    path = main_checkpoint_path(momentum)
    if os.path.exists(path):
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                row["seed"] = int(row["seed"])
                for key in ("acquisition_proxy_dependence", "final_proxy_dependence"):
                    row[key] = float(row[key]) if row[key] not in (None, "") else None
                rows_by_seed.setdefault(row["seed"], []).append(row)
        for seed, rows in rows_by_seed.items():
            if len(rows) == 4:
                done_seeds.add(seed)
    return done_seeds, rows_by_seed


def append_main_checkpoint_rows(momentum, rows):
    path = main_checkpoint_path(momentum)
    file_exists = os.path.exists(path)
    with open(path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CHECKPOINT_FIELDNAMES)
        if not file_exists:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run_main(momentum, lr):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    n1_summaries = []
    n2_summaries = []

    done_seeds, rows_by_seed = load_main_checkpoint(momentum)
    if done_seeds:
        print(f"momentum-sweep main m={momentum} resuming: {len(done_seeds)}/{len(SEEDS)} seeds already checkpointed", flush=True)

    for seed in SEEDS:
        if seed in done_seeds:
            for row in rows_by_seed[seed]:
                target = n1_summaries if row["n_group"] == "n1" else n2_summaries
                target.append({k: v for k, v in row.items() if k != "n_group"})
            print(f"momentum-sweep main m={momentum} seed={seed} already checkpointed, skipping", flush=True)
            continue

        seed_rows = []
        print(f"momentum-sweep main m={momentum} N1 decorrelate seed={seed}", flush=True)
        r = run_decorrelate_arm(momentum, lr, [VALIDITY], 0, seed)
        n1_summaries.append(r)
        seed_rows.append({**r, "n_group": "n1"})
        print(f"momentum-sweep main m={momentum} N1 naive seed={seed}", flush=True)
        r = run_naive_arm(momentum, lr, [VALIDITY], 0, seed)
        n1_summaries.append(r)
        seed_rows.append({**r, "n_group": "n1"})
        print(f"momentum-sweep main m={momentum} N2 decorrelate_0 seed={seed}", flush=True)
        r = run_decorrelate_arm(momentum, lr, [VALIDITY, VALIDITY], 0, seed)
        n2_summaries.append(r)
        seed_rows.append({**r, "n_group": "n2"})
        print(f"momentum-sweep main m={momentum} N2 naive_0 seed={seed}", flush=True)
        r = run_naive_arm(momentum, lr, [VALIDITY, VALIDITY], 0, seed)
        n2_summaries.append(r)
        seed_rows.append({**r, "n_group": "n2"})
        append_main_checkpoint_rows(momentum, seed_rows)

    write_csv(os.path.join(RESULTS_DIR, f"symbolic_stabilization_momentum_sweep_m{momentum}_n1_summaries.csv"), n1_summaries, ["label", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"])
    write_csv(os.path.join(RESULTS_DIR, f"symbolic_stabilization_momentum_sweep_m{momentum}_n2_summaries.csv"), n2_summaries, ["label", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"])

    return n1_summaries, n2_summaries


def run():
    all_n1 = {}
    all_n2 = {}
    selected_lrs = {}
    for momentum in MOMENTUM_LEVELS:
        best_lr, means = run_calibration_sweep(momentum)
        print(f"momentum-sweep m={momentum} calibration complete. means={means}, selected lr={best_lr}", flush=True)
        selected_lrs[momentum] = best_lr
        n1_summaries, n2_summaries = run_main(momentum, best_lr)
        all_n1[momentum] = n1_summaries
        all_n2[momentum] = n2_summaries

    def vals(momentum, n_group, label):
        source = all_n1[momentum] if n_group == "n1" else all_n2[momentum]
        return [abs(r["final_proxy_dependence"]) for r in source if r["label"] == label]

    momentum0_n1 = load_momentum0("n1", "decorrelate")
    momentum0_n2 = load_momentum0("n2", "decorrelate")
    adam_cal_n1 = load_adam_calibrated("n1", "decorrelate")
    adam_cal_n2 = load_adam_calibrated("n2", "decorrelate")
    linear_raw_n1 = load_linear_raw_n1("decorrelate")
    linear_raw_n2 = load_linear_raw_n2("decorrelate")

    uncorrected = []
    results = []
    for momentum in MOMENTUM_LEVELS:
        n1_decorrelate = vals(momentum, "n1", "decorrelate")
        n1_naive = vals(momentum, "n1", "naive")
        n2_decorrelate = vals(momentum, "n2", "decorrelate")
        n2_naive = vals(momentum, "n2", "naive")

        momentum0_n2_naive = load_momentum0("n2", "naive")
        sanity_test = compare_groups(n2_naive, momentum0_n2_naive)
        sanity_d = cohens_d(n2_naive, momentum0_n2_naive)
        uncorrected.append({"test": f"m{momentum}_N2_naive_baseline_sanity_check", "group_a_mean": round(mean(n2_naive), 6), "group_b_mean": round(mean(momentum0_n2_naive), 6), "stat": round(float(sanity_test["t_stat"]), 6), "p_value": round(float(sanity_test["p_value"]), 6), "cohens_d": round(float(sanity_d), 6)})

        n1_test = compare_groups(n1_decorrelate, n1_naive)
        n1_d = cohens_d(n1_decorrelate, n1_naive)
        uncorrected.append({"test": f"m{momentum}_N1_own_effect", "group_a_mean": round(mean(n1_decorrelate), 6), "group_b_mean": round(mean(n1_naive), 6), "stat": round(float(n1_test["t_stat"]), 6), "p_value": round(float(n1_test["p_value"]), 6), "cohens_d": round(float(n1_d), 6)})

        n2_test = compare_groups(n2_decorrelate, n2_naive)
        n2_d = cohens_d(n2_decorrelate, n2_naive)
        uncorrected.append({"test": f"m{momentum}_N2_own_effect", "group_a_mean": round(mean(n2_decorrelate), 6), "group_b_mean": round(mean(n2_naive), 6), "stat": round(float(n2_test["t_stat"]), 6), "p_value": round(float(n2_test["p_value"]), 6), "cohens_d": round(float(n2_d), 6)})

        interference_test = compare_groups(n2_decorrelate, n1_decorrelate)
        interference_d = cohens_d(n2_decorrelate, n1_decorrelate)
        uncorrected.append({"test": f"m{momentum}_interference_N2_vs_N1", "group_a_mean": round(mean(n2_decorrelate), 6), "group_b_mean": round(mean(n1_decorrelate), 6), "stat": round(float(interference_test["t_stat"]), 6), "p_value": round(float(interference_test["p_value"]), 6), "cohens_d": round(float(interference_d), 6)})

        diff_a1, diff_b1, z1, p1 = difference_in_differences(momentum0_n1, momentum0_n2, n1_decorrelate, n2_decorrelate)
        results.append({"test": f"S15_m{momentum}_DiD_vs_momentum0", "group_a_mean": round(diff_a1, 6), "group_b_mean": round(diff_b1, 6), "stat": round(float(z1), 6), "p_value": round(float(p1), 6), "cohens_d": None})
        diff_a2, diff_b2, z2, p2 = difference_in_differences(n1_decorrelate, n2_decorrelate, adam_cal_n1, adam_cal_n2)
        results.append({"test": f"S15_m{momentum}_DiD_vs_adam_calibrated", "group_a_mean": round(diff_a2, 6), "group_b_mean": round(diff_b2, 6), "stat": round(float(z2), 6), "p_value": round(float(p2), 6), "cohens_d": None})

    adjusted = holm_bonferroni([r["p_value"] for r in results])
    for r, adj in zip(results, adjusted):
        r["holm_adjusted_p"] = round(adj, 6)
        r["significant"] = bool(adj < 0.05)
    for r in uncorrected:
        r["holm_adjusted_p"] = None
        r["significant"] = None

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_momentum_sweep_criteria.csv"),
        uncorrected + results,
        ["test", "group_a_mean", "group_b_mean", "stat", "p_value", "holm_adjusted_p", "cohens_d", "significant"],
    )

    ratios = {
        0.0: mean(momentum0_n2) / mean(momentum0_n1),
        "adam": mean(adam_cal_n2) / mean(adam_cal_n1),
        "linear_raw": mean(linear_raw_n2) / mean(linear_raw_n1),
    }
    for momentum in MOMENTUM_LEVELS:
        n1_decorrelate = vals(momentum, "n1", "decorrelate")
        n2_decorrelate = vals(momentum, "n2", "decorrelate")
        ratios[momentum] = mean(n2_decorrelate) / mean(n1_decorrelate)

    lines = [
        "# Symbolic Stabilization: Is Momentum's Effect on Retention Graded or a Step Function? (S15)",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/symbolic_stabilization_momentum_sweep_architecture.md before any of the data below was collected. momentum=0 and Adam-calibrated data are reused from already-committed results rather than rerun.",
        "",
        f"## Selected learning rates: {selected_lrs}",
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
            "## Retention ratios across the full momentum dose-response (descriptive)",
            "",
            "| condition | retention ratio |",
            "|---|---:|",
            f"| linear_raw (reference) | {ratios['linear_raw']:.4f} |",
            f"| SGD, momentum=0.0 (reused) | {ratios[0.0]:.4f} |",
            f"| SGD, momentum=0.5 (this experiment) | {ratios[0.5]:.4f} |",
            f"| SGD, momentum=0.9 (this experiment) | {ratios[0.9]:.4f} |",
            f"| Adam, calibrated (reused, momentum + adaptive normalization) | {ratios['adam']:.4f} |",
        ]
    )
    with open(os.path.join(REPORTS_DIR, "symbolic_stabilization_momentum_sweep_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return results


if __name__ == "__main__":
    run()
