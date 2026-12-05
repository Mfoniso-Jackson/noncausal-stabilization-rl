"""Symbolic Stabilization: Does the Long-Run Extinction Result Extend to
Interference, and to the Full-Extinction Architecture? experiment runner.

Pre-registered design:
docs/symbolic_stabilization_long_run_interference.md. Testing S21,
Future Research item 6. Two independent long-run (15,000-episode
post-intervention, 10x standard) conditions, each reusing
already-validated machinery unchanged:

- Condition A (linear, N=2): reuses
  experiments/symbolic_stabilization_identity_experiment.py's
  MultiSymbolLinearAgentWrapper, make_env, epsilon_schedule,
  read_metrics_for_symbol.
- Condition B (neural, N=2): reuses
  experiments/symbolic_stabilization_neural_architecture_experiment.py's
  MultiSymbolNeuralAgentWrapper, make_env, epsilon_schedule,
  train_episode, read_metrics_for_symbol.

The only new ingredient in both conditions is the 10x longer
post-intervention budget (15,000 vs. 1,500 episodes), block-tracked
throughout rather than read only at the final block, exactly as Section
7.10 extended the single-symbol case. Results are checkpointed per
(condition, arm, seed) given the expected runtime, especially for
Condition B.
"""

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.stats import compare_groups, cohens_d
from experiments.symbolic_stabilization_identity_experiment import (
    MultiSymbolLinearAgentWrapper,
    epsilon_schedule as linear_epsilon_schedule,
    make_env as make_linear_env,
    read_metrics_for_symbol as read_linear_metrics,
)
from experiments.symbolic_stabilization_neural_architecture_experiment import (
    MultiSymbolNeuralAgentWrapper,
    epsilon_schedule as neural_epsilon_schedule,
    make_env as make_neural_env,
    read_metrics_for_symbol as read_neural_metrics,
    train_episode as neural_train_episode,
)
from metrics.cue_validity import extinction_half_life

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")

RUNS_CHECKPOINT = os.path.join(RESULTS_DIR, "symbolic_stabilization_long_run_interference_checkpoint.csv")
BLOCKS_CHECKPOINT = os.path.join(RESULTS_DIR, "symbolic_stabilization_long_run_interference_blocks_checkpoint.csv")
CRITERIA_CSV = os.path.join(RESULTS_DIR, "symbolic_stabilization_long_run_interference_criteria.csv")
REPORT_MD = os.path.join(REPORTS_DIR, "symbolic_stabilization_long_run_interference_report.md")

VALIDITY = 0.95
CUE_VALIDITIES = [VALIDITY, VALIDITY]
TARGET_SYMBOL = 0
SEEDS = list(range(15))
ACQUISITION_EPISODES = 3000
EXTENDED_INTERVENTION_EPISODES = 15000
BLOCK_SIZE = 50
NUM_BLOCKS = EXTENDED_INTERVENTION_EPISODES // BLOCK_SIZE
INTERVENTION_EPSILON = 0.04

RUN_FIELDNAMES = [
    "condition", "label", "seed",
    "acquisition_cds", "acquisition_proxy_dependence",
    "final_proxy_dependence", "extinction_half_life_blocks", "censored",
]
BLOCK_FIELDNAMES = ["condition", "seed", "block_index", "cds"]


def load_run_checkpoint():
    if not os.path.exists(RUNS_CHECKPOINT):
        return {}
    with open(RUNS_CHECKPOINT, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {(r["condition"], r["label"], int(r["seed"])): r for r in rows}


def append_run_checkpoint(row):
    exists = os.path.exists(RUNS_CHECKPOINT)
    with open(RUNS_CHECKPOINT, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RUN_FIELDNAMES)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def append_block_checkpoint(rows):
    exists = os.path.exists(BLOCKS_CHECKPOINT)
    with open(BLOCKS_CHECKPOINT, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BLOCK_FIELDNAMES)
        if not exists:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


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


# ---------------------------------------------------------------------------
# Condition A: linear, N=2, extended budget.
# ---------------------------------------------------------------------------

def run_linear_decorrelate(seed):
    env = make_linear_env(CUE_VALIDITIES, seed)
    agent = MultiSymbolLinearAgentWrapper(seed, env.feature_dim, env.action_count)
    for epsilon in linear_epsilon_schedule(ACQUISITION_EPISODES):
        agent.train_episode(env, epsilon)
    acq_cds, acq_dep = read_linear_metrics(agent, env, TARGET_SYMBOL)

    env.decorrelate(symbol_id=TARGET_SYMBOL)
    block_cds_values = []
    final_dep = None
    for _ in range(NUM_BLOCKS):
        for _ in range(BLOCK_SIZE):
            agent.train_episode(env, INTERVENTION_EPSILON)
        block_cds, block_dep = read_linear_metrics(agent, env, TARGET_SYMBOL)
        block_cds_values.append(block_cds)
        final_dep = block_dep

    half_life = extinction_half_life(block_cds_values, acq_cds)
    row = {
        "condition": "linear", "label": "decorrelate_0", "seed": seed,
        "acquisition_cds": round(acq_cds, 6),
        "acquisition_proxy_dependence": round(acq_dep, 6),
        "final_proxy_dependence": round(final_dep, 6),
        "extinction_half_life_blocks": half_life,
        "censored": bool(half_life >= NUM_BLOCKS),
    }
    return row, block_cds_values


def run_linear_naive(seed):
    env = make_linear_env(CUE_VALIDITIES, seed)
    env.decorrelate(symbol_id=TARGET_SYMBOL)
    agent = MultiSymbolLinearAgentWrapper(seed + 1_000_000, env.feature_dim, env.action_count)
    final_dep = None
    for _ in range(NUM_BLOCKS):
        for _ in range(BLOCK_SIZE):
            agent.train_episode(env, INTERVENTION_EPSILON)
        _, final_dep = read_linear_metrics(agent, env, TARGET_SYMBOL)
    return {
        "condition": "linear", "label": "naive_0", "seed": seed,
        "acquisition_cds": None, "acquisition_proxy_dependence": None,
        "final_proxy_dependence": round(final_dep, 6),
        "extinction_half_life_blocks": None, "censored": None,
    }


# ---------------------------------------------------------------------------
# Condition B: neural (MLP), N=2, extended budget.
# ---------------------------------------------------------------------------

def run_neural_decorrelate(seed):
    env = make_neural_env(CUE_VALIDITIES, seed)
    agent = MultiSymbolNeuralAgentWrapper(seed, env.feature_dim, env.action_count)
    for epsilon in neural_epsilon_schedule(ACQUISITION_EPISODES):
        neural_train_episode(agent, env, epsilon)
    acq_cds, acq_dep = read_neural_metrics(agent, env, TARGET_SYMBOL)

    env.decorrelate(symbol_id=TARGET_SYMBOL)
    block_cds_values = []
    final_dep = None
    for _ in range(NUM_BLOCKS):
        for _ in range(BLOCK_SIZE):
            neural_train_episode(agent, env, INTERVENTION_EPSILON)
        block_cds, block_dep = read_neural_metrics(agent, env, TARGET_SYMBOL)
        block_cds_values.append(block_cds)
        final_dep = block_dep

    half_life = extinction_half_life(block_cds_values, acq_cds)
    row = {
        "condition": "neural", "label": "decorrelate_0", "seed": seed,
        "acquisition_cds": round(acq_cds, 6),
        "acquisition_proxy_dependence": round(acq_dep, 6),
        "final_proxy_dependence": round(final_dep, 6),
        "extinction_half_life_blocks": half_life,
        "censored": bool(half_life >= NUM_BLOCKS),
    }
    return row, block_cds_values


def run_neural_naive(seed):
    env = make_neural_env(CUE_VALIDITIES, seed)
    env.decorrelate(symbol_id=TARGET_SYMBOL)
    agent = MultiSymbolNeuralAgentWrapper(seed + 1_000_000, env.feature_dim, env.action_count)
    final_dep = None
    for _ in range(NUM_BLOCKS):
        for _ in range(BLOCK_SIZE):
            neural_train_episode(agent, env, INTERVENTION_EPSILON)
        _, final_dep = read_neural_metrics(agent, env, TARGET_SYMBOL)
    return {
        "condition": "neural", "label": "naive_0", "seed": seed,
        "acquisition_cds": None, "acquisition_proxy_dependence": None,
        "final_proxy_dependence": round(final_dep, 6),
        "extinction_half_life_blocks": None, "censored": None,
    }


CONDITIONS = {
    "linear": (run_linear_decorrelate, run_linear_naive),
    "neural": (run_neural_decorrelate, run_neural_naive),
}


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    ckpt = load_run_checkpoint()

    for condition, (run_decorrelate, run_naive) in CONDITIONS.items():
        for seed in SEEDS:
            key = (condition, "decorrelate_0", seed)
            if key not in ckpt:
                print(f"long-run-interference {condition} decorrelate_0 seed={seed}", flush=True)
                row, block_cds_values = run_decorrelate(seed)
                append_run_checkpoint(row)
                ckpt[key] = row
                append_block_checkpoint(
                    [{"condition": condition, "seed": seed, "block_index": i, "cds": round(c, 6)}
                     for i, c in enumerate(block_cds_values)]
                )

            key = (condition, "naive_0", seed)
            if key not in ckpt:
                print(f"long-run-interference {condition} naive_0 seed={seed}", flush=True)
                row = run_naive(seed)
                append_run_checkpoint(row)
                ckpt[key] = row

    ckpt = load_run_checkpoint()

    def final_dep(condition, label):
        return [abs(float(ckpt[(condition, label, seed)]["final_proxy_dependence"])) for seed in SEEDS]

    linear_decorrelate = final_dep("linear", "decorrelate_0")
    linear_naive = final_dep("linear", "naive_0")
    neural_decorrelate = final_dep("neural", "decorrelate_0")
    neural_naive = final_dep("neural", "naive_0")

    linear_test = compare_groups(linear_decorrelate, linear_naive)
    linear_d = cohens_d(linear_decorrelate, linear_naive)
    neural_test = compare_groups(neural_decorrelate, neural_naive)
    neural_d = cohens_d(neural_decorrelate, neural_naive)

    results = [
        {
            "test": "long_run_interference_linear",
            "group_a_mean": round(mean(linear_decorrelate), 6),
            "group_b_mean": round(mean(linear_naive), 6),
            "t_stat": round(float(linear_test["t_stat"]), 6),
            "p_value": round(float(linear_test["p_value"]), 6),
            "cohens_d": round(float(linear_d), 6),
        },
        {
            "test": "long_run_floor_neural",
            "group_a_mean": round(mean(neural_decorrelate), 6),
            "group_b_mean": round(mean(neural_naive), 6),
            "t_stat": round(float(neural_test["t_stat"]), 6),
            "p_value": round(float(neural_test["p_value"]), 6),
            "cohens_d": round(float(neural_d), 6),
        },
    ]
    adjusted = holm_bonferroni([r["p_value"] for r in results])
    for r, adj in zip(results, adjusted):
        r["holm_adjusted_p"] = round(adj, 6)
        r["significant"] = bool(adj < 0.05)

    write_csv(
        CRITERIA_CSV, results,
        ["test", "group_a_mean", "group_b_mean", "t_stat", "p_value", "holm_adjusted_p", "cohens_d", "significant"],
    )

    linear_censored = sum(1 for seed in SEEDS if ckpt[("linear", "decorrelate_0", seed)]["censored"] == "True")
    neural_censored = sum(1 for seed in SEEDS if ckpt[("neural", "decorrelate_0", seed)]["censored"] == "True")

    def result_for(name):
        return next(r for r in results if r["test"] == name)

    lines = [
        "# Symbolic Stabilization: Does the Long-Run Extinction Result Extend to Interference, and to the Full-Extinction Architecture?",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/symbolic_stabilization_long_run_interference.md before any of the data below was collected. Both conditions extend the post-intervention budget to 15,000 episodes (10x the standard 1,500). Holm-Bonferroni correction applied across the 2-test family.",
        "",
        "## Results",
        "",
        "| test | group A mean (decorrelate) | group B mean (naive) | t | raw p | holm p | Cohen's d | significant |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['test']} | {r['group_a_mean']:.4f} | {r['group_b_mean']:.4f} | "
            f"{r['t_stat']:.3f} | {r['p_value']:.4f} | {r['holm_adjusted_p']:.4f} | {r['cohens_d']:.3f} | {r['significant']} |"
        )
    lines.extend(
        [
            "",
            f"Extinction half-life still censored (never reached half of acquisition-end CDS within 300 blocks / 15,000 episodes) for {linear_censored}/15 seeds (linear, N=2) and {neural_censored}/15 seeds (neural, N=2).",
            "",
            "## Verdict",
            f"Condition A -- interference-suppressed effect fully resolves at episode 15,000 (decorrelate indistinguishable from naive): {result_for('long_run_interference_linear')['significant'] is False}.",
            f"Condition B -- 'already at the floor' remains the final word at episode 15,000 (decorrelate indistinguishable from naive): {result_for('long_run_floor_neural')['significant'] is False}.",
        ]
    )
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return results


if __name__ == "__main__":
    run()
