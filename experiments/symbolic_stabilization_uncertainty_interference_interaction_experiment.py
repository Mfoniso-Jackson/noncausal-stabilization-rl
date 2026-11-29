"""Symbolic Stabilization: Does Uncertainty Modulate the Interference
Effect? experiment runner.

Pre-registered design:
docs/symbolic_stabilization_uncertainty_interference_interaction.md.
Reuses experiments/symbolic_stabilization_identity_experiment.py's
MultiSymbolLinearAgentWrapper, make_env, epsilon_schedule, mean, and
read_metrics_for_symbol unchanged. The only new ingredient is
reward_noise=0.6 added to the N=2 (both symbols valid) environment --
three of the four cells needed for the difference-in-differences test
already exist in committed results; this script collects the one new
cell (N=2, noise=0.6) and computes the interaction test.
"""

import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.stats import compare_groups, cohens_d
from env.multi_symbol_cue_validity_env import MultiSymbolCueValidityEnv
from experiments.symbolic_stabilization_identity_experiment import (
    ACQUISITION_EPISODES,
    BLOCK_SIZE,
    INTERVENTION_EPSILON,
    NUM_BLOCKS,
    SEEDS,
    MultiSymbolLinearAgentWrapper,
    epsilon_schedule,
    mean,
    read_metrics_for_symbol,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")
N1_SUMMARY_CSV = os.path.join(RESULTS_DIR, "cue_validity_proxy_dependence_summaries.csv")
N1_NOISE_SUMMARY_CSV = os.path.join(RESULTS_DIR, "cue_validity_uncertainty_sweep_summaries.csv")
N2_SUMMARY_CSV = os.path.join(RESULTS_DIR, "symbolic_stabilization_identity_summaries.csv")

TARGET_VALIDITY = 0.95
REWARD_NOISE = 0.6


def make_env_with_noise(validities, reward_noise, seed):
    return MultiSymbolCueValidityEnv(validities, cue_phase=4, target_phase=4, reward_noise=reward_noise, seed=seed)


def run_decorrelate_arm(seed):
    env = make_env_with_noise([TARGET_VALIDITY, TARGET_VALIDITY], REWARD_NOISE, seed)
    agent = MultiSymbolLinearAgentWrapper(seed, env.feature_dim, env.action_count)
    for epsilon in epsilon_schedule(ACQUISITION_EPISODES):
        agent.train_episode(env, epsilon)
    _, acq_dep = read_metrics_for_symbol(agent, env, 0)

    env.decorrelate(symbol_id=0)
    for _ in range(NUM_BLOCKS):
        for _ in range(BLOCK_SIZE):
            agent.train_episode(env, INTERVENTION_EPSILON)
    _, final_dep = read_metrics_for_symbol(agent, env, 0)

    return {
        "label": "decorrelate_0",
        "seed": seed,
        "acquisition_proxy_dependence": round(acq_dep, 6),
        "final_proxy_dependence": round(final_dep, 6),
    }


def run_naive_arm(seed):
    env = make_env_with_noise([TARGET_VALIDITY, TARGET_VALIDITY], REWARD_NOISE, seed)
    env.decorrelate(symbol_id=0)
    agent = MultiSymbolLinearAgentWrapper(seed + 1_000_000, env.feature_dim, env.action_count)
    for _ in range(NUM_BLOCKS):
        for _ in range(BLOCK_SIZE):
            agent.train_episode(env, INTERVENTION_EPSILON)
    _, final_dep = read_metrics_for_symbol(agent, env, 0)
    return {
        "label": "naive_0",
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


def sem(values):
    n = len(values)
    if n <= 1:
        return 0.0
    m = mean(values)
    var = sum((x - m) ** 2 for x in values) / (n - 1)
    return math.sqrt(var / n)


def load_n1_noise0():
    with open(N1_SUMMARY_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [abs(float(r["final_block_proxy_dependence"])) for r in rows if r["agent_type"] == "linear_raw" and r["label"] == "v0.95_decorrelate"]


def load_n1_noise06():
    with open(N1_NOISE_SUMMARY_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [abs(float(r["final_proxy_dependence"])) for r in rows if r["label"] == "decorrelate" and r["validity"] == "0.95" and r["reward_noise"] == "0.6"]


def load_n2_noise0():
    with open(N2_SUMMARY_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [abs(float(r["final_proxy_dependence_target"])) for r in rows if r["label"] == "decorrelate_0"]


def write_csv(path, rows, fieldnames):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    summaries = []

    for seed in SEEDS:
        print(f"uncertainty-interference decorrelate_0 seed={seed}", flush=True)
        summaries.append(run_decorrelate_arm(seed))
        print(f"uncertainty-interference naive_0 seed={seed}", flush=True)
        summaries.append(run_naive_arm(seed))

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_uncertainty_interference_summaries.csv"),
        summaries,
        ["label", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"],
    )

    n2_noise06_decorrelate = [abs(r["final_proxy_dependence"]) for r in summaries if r["label"] == "decorrelate_0"]
    n2_noise06_naive = [abs(r["final_proxy_dependence"]) for r in summaries if r["label"] == "naive_0"]
    n1_noise0 = load_n1_noise0()
    n1_noise06 = load_n1_noise06()
    n2_noise0 = load_n2_noise0()

    results = []

    # Test 2: N2 vs N1, at noise=0.6.
    test = compare_groups(n1_noise06, n2_noise06_decorrelate)
    d = cohens_d(n1_noise06, n2_noise06_decorrelate)
    results.append(
        {
            "test": "N2_vs_N1_at_noise06",
            "group_a_mean": round(mean(n2_noise06_decorrelate), 6),
            "group_b_mean": round(mean(n1_noise06), 6),
            "stat": round(float(test["t_stat"]), 6),
            "p_value": round(float(test["p_value"]), 6),
            "cohens_d": round(float(d), 6),
        }
    )

    # Test 3: difference-in-differences.
    diff_noise0 = mean(n1_noise0) - mean(n2_noise0)
    diff_noise06 = mean(n1_noise06) - mean(n2_noise06_decorrelate)
    se_diff_noise0 = math.sqrt(sem(n1_noise0) ** 2 + sem(n2_noise0) ** 2)
    se_diff_noise06 = math.sqrt(sem(n1_noise06) ** 2 + sem(n2_noise06_decorrelate) ** 2)
    did = diff_noise06 - diff_noise0
    se_did = math.sqrt(se_diff_noise0 ** 2 + se_diff_noise06 ** 2)
    z_stat = did / se_did if se_did > 0 else float("nan")
    # Two-sided normal-approximation p-value.
    from math import erf

    p_value_did = 2.0 * (1.0 - 0.5 * (1.0 + erf(abs(z_stat) / math.sqrt(2.0))))
    results.append(
        {
            "test": "difference_in_differences",
            "group_a_mean": round(diff_noise06, 6),
            "group_b_mean": round(diff_noise0, 6),
            "stat": round(float(z_stat), 6),
            "p_value": round(float(p_value_did), 6),
            "cohens_d": None,
        }
    )

    adjusted = holm_bonferroni([r["p_value"] for r in results])
    for r, adj in zip(results, adjusted):
        r["holm_adjusted_p"] = round(adj, 6)
        r["significant"] = bool(adj < 0.05)

    own_effect_test = compare_groups(n2_noise06_decorrelate, n2_noise06_naive)
    own_effect_d = cohens_d(n2_noise06_decorrelate, n2_noise06_naive)
    own_effect = {
        "test": "own_effect_manipulation_check",
        "group_a_mean": round(mean(n2_noise06_decorrelate), 6),
        "group_b_mean": round(mean(n2_noise06_naive), 6),
        "stat": round(float(own_effect_test["t_stat"]), 6),
        "p_value": round(float(own_effect_test["p_value"]), 6),
        "cohens_d": round(float(own_effect_d), 6),
        "holm_adjusted_p": None,
        "significant": None,
    }

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_uncertainty_interference_criteria.csv"),
        results + [own_effect],
        ["test", "group_a_mean", "group_b_mean", "stat", "p_value", "holm_adjusted_p", "cohens_d", "significant"],
    )

    def result_for(name):
        return next(r for r in results if r["test"] == name)

    n2n1 = result_for("N2_vs_N1_at_noise06")
    did_r = result_for("difference_in_differences")

    lines = [
        "# Symbolic Stabilization: Does Uncertainty Modulate the Interference Effect?",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/symbolic_stabilization_uncertainty_interference_interaction.md before any of the data below was collected. Only the N=2, noise=0.6 cell is new data; the other three cells (N=1 noise=0, N=1 noise=0.6, N=2 noise=0) are already-committed results. Holm-Bonferroni correction applied across the 2-test primary family; the own-effect manipulation check is reported uncorrected.",
        "",
        "## Four-cell summary",
        "",
        "| N | noise=0.0 | noise=0.6 |",
        "|---:|---:|---:|",
        f"| 1 | {mean(n1_noise0):.4f} | {mean(n1_noise06):.4f} |",
        f"| 2 | {mean(n2_noise0):.4f} | {mean(n2_noise06_decorrelate):.4f} |",
        "",
        "## Results",
        "",
        "| test | group A mean | group B mean | stat | raw p | holm p | Cohen's d | significant |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        d_str = f"{r['cohens_d']:.3f}" if r["cohens_d"] is not None else "n/a"
        lines.append(
            f"| {r['test']} | {r['group_a_mean']:.4f} | {r['group_b_mean']:.4f} | "
            f"{r['stat']:.3f} | {r['p_value']:.4f} | {r['holm_adjusted_p']:.4f} | {d_str} | {r['significant']} |"
        )
    lines.append(
        f"| {own_effect['test']} (uncorrected) | {own_effect['group_a_mean']:.4f} | {own_effect['group_b_mean']:.4f} | "
        f"{own_effect['stat']:.3f} | {own_effect['p_value']:.4f} | n/a | {own_effect['cohens_d']:.3f} | n/a |"
    )

    lines.extend(
        [
            "",
            "## Verdict",
            f"Interference (N1-to-N2 drop) present at noise=0.6: {n2n1['significant']}.",
            f"Interference magnitude at noise=0.0: {did_r['group_b_mean']:.4f}. At noise=0.6: {did_r['group_a_mean']:.4f}.",
            f"Interference magnitude differs between noise levels (difference-in-differences, corrected): {did_r['significant']}.",
        ]
    )
    with open(os.path.join(REPORTS_DIR, "symbolic_stabilization_uncertainty_interference_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return results


if __name__ == "__main__":
    run()
