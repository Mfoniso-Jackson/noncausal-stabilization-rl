"""Symbolic Stabilization: Extended Dose-Response (N=4, N=5) experiment runner.

Pre-registered design: docs/symbolic_stabilization_extended_dose_response.md.
Reuses experiments/symbolic_stabilization_identity_experiment.py's
MultiSymbolLinearAgentWrapper, make_env, epsilon_schedule, mean, and
read_metrics_for_symbol unchanged (all already N-agnostic). Generalizes
the N=3 experiment's run_decorrelate_arm/run_naive_arm pattern to
arbitrary N, testing only symbols 0 and 1 (a lighter symmetry check than
N=3's exhaustive one, justified in the pre-registration).
"""

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.stats import compare_groups, cohens_d
from experiments.symbolic_stabilization_identity_experiment import (
    ACQUISITION_EPISODES,
    BLOCK_SIZE,
    INTERVENTION_EPSILON,
    NUM_BLOCKS,
    SEEDS,
    MultiSymbolLinearAgentWrapper,
    epsilon_schedule,
    make_env,
    mean,
    read_metrics_for_symbol,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")
THREE_SYMBOL_SUMMARY_CSV = os.path.join(RESULTS_DIR, "symbolic_stabilization_three_symbol_summaries.csv")
SINGLE_SYMBOL_SUMMARY_CSV = os.path.join(RESULTS_DIR, "cue_validity_proxy_dependence_summaries.csv")

VALIDITY = 0.95
N_VALUES = [4, 5]
TARGET_SYMBOLS = [0, 1]


def run_decorrelate_arm(num_symbols, target_symbol, seed):
    env = make_env([VALIDITY] * num_symbols, seed)
    agent = MultiSymbolLinearAgentWrapper(seed, env.feature_dim, env.action_count)
    for epsilon in epsilon_schedule(ACQUISITION_EPISODES):
        agent.train_episode(env, epsilon)
    _, acq_dep = read_metrics_for_symbol(agent, env, target_symbol)

    env.decorrelate(symbol_id=target_symbol)
    for _ in range(NUM_BLOCKS):
        for _ in range(BLOCK_SIZE):
            agent.train_episode(env, INTERVENTION_EPSILON)
    _, final_dep = read_metrics_for_symbol(agent, env, target_symbol)

    return {
        "label": f"decorrelate_{target_symbol}",
        "num_symbols": num_symbols,
        "target_symbol": target_symbol,
        "seed": seed,
        "acquisition_proxy_dependence": round(acq_dep, 6),
        "final_proxy_dependence": round(final_dep, 6),
    }


def run_naive_arm(num_symbols, target_symbol, seed):
    env = make_env([VALIDITY] * num_symbols, seed)
    env.decorrelate(symbol_id=target_symbol)
    agent = MultiSymbolLinearAgentWrapper(seed + 1_000_000, env.feature_dim, env.action_count)
    for _ in range(NUM_BLOCKS):
        for _ in range(BLOCK_SIZE):
            agent.train_episode(env, INTERVENTION_EPSILON)
    _, final_dep = read_metrics_for_symbol(agent, env, target_symbol)
    return {
        "label": f"naive_{target_symbol}",
        "num_symbols": num_symbols,
        "target_symbol": target_symbol,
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


def values_for(summaries, num_symbols, label):
    return [abs(r["final_proxy_dependence"]) for r in summaries if r["num_symbols"] == num_symbols and r["label"] == label]


def load_n3_decorrelate_0():
    with open(THREE_SYMBOL_SUMMARY_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [abs(float(r["final_proxy_dependence_0"])) for r in rows if r["label"] == "decorrelate_0"]


def load_single_symbol_decorrelate():
    expected_label = f"v{VALIDITY}_decorrelate"
    with open(SINGLE_SYMBOL_SUMMARY_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [abs(float(r["final_block_proxy_dependence"])) for r in rows if r["agent_type"] == "linear_raw" and r["label"] == expected_label]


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

    for n in N_VALUES:
        for target in TARGET_SYMBOLS:
            for seed in SEEDS:
                print(f"extended-dose-response N={n} decorrelate_{target} seed={seed}", flush=True)
                summaries.append(run_decorrelate_arm(n, target, seed))
                print(f"extended-dose-response N={n} naive_{target} seed={seed}", flush=True)
                summaries.append(run_naive_arm(n, target, seed))

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_extended_dose_response_summaries.csv"),
        summaries,
        ["label", "num_symbols", "target_symbol", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"],
    )

    results = []
    per_n_sym0 = {}

    # 1. Own-effect replication.
    for n in N_VALUES:
        for target in TARGET_SYMBOLS:
            decorrelate = values_for(summaries, n, f"decorrelate_{target}")
            naive = values_for(summaries, n, f"naive_{target}")
            if target == 0:
                per_n_sym0[n] = decorrelate
            test = compare_groups(decorrelate, naive)
            d = cohens_d(decorrelate, naive)
            results.append(
                {
                    "test": f"own_effect_N{n}_symbol_{target}",
                    "group_a_mean": round(mean(decorrelate), 6),
                    "group_b_mean": round(mean(naive), 6),
                    "t_stat": round(float(test["t_stat"]), 6),
                    "p_value": round(float(test["p_value"]), 6),
                    "cohens_d": round(float(d), 6),
                }
            )

    # 2. Dose-response continuation.
    n3 = load_n3_decorrelate_0()
    n1 = load_single_symbol_decorrelate()
    for name, group_a, group_b in (
        ("N4_vs_N3", per_n_sym0[4], n3),
        ("N5_vs_N4", per_n_sym0[5], per_n_sym0[4]),
        ("N5_vs_N1", per_n_sym0[5], n1),
    ):
        test = compare_groups(group_a, group_b)
        d = cohens_d(group_a, group_b)
        results.append(
            {
                "test": name,
                "group_a_mean": round(mean(group_a), 6),
                "group_b_mean": round(mean(group_b), 6),
                "t_stat": round(float(test["t_stat"]), 6),
                "p_value": round(float(test["p_value"]), 6),
                "cohens_d": round(float(d), 6),
            }
        )

    # 3. Symmetry at each N.
    for n in N_VALUES:
        sym0 = values_for(summaries, n, "decorrelate_0")
        sym1 = values_for(summaries, n, "decorrelate_1")
        test = compare_groups(sym0, sym1)
        d = cohens_d(sym0, sym1)
        results.append(
            {
                "test": f"symmetry_check_N{n}",
                "group_a_mean": round(mean(sym0), 6),
                "group_b_mean": round(mean(sym1), 6),
                "t_stat": round(float(test["t_stat"]), 6),
                "p_value": round(float(test["p_value"]), 6),
                "cohens_d": round(float(d), 6),
            }
        )

    adjusted = holm_bonferroni([r["p_value"] for r in results])
    for r, adj in zip(results, adjusted):
        r["holm_adjusted_p"] = round(adj, 6)
        r["significant"] = bool(adj < 0.05)

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_extended_dose_response_criteria.csv"),
        results,
        ["test", "group_a_mean", "group_b_mean", "t_stat", "p_value", "holm_adjusted_p", "cohens_d", "significant"],
    )

    def result_for(name):
        return next(r for r in results if r["test"] == name)

    lines = [
        "# Symbolic Stabilization: Extended Dose-Response (N=4, N=5)",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/symbolic_stabilization_extended_dose_response.md before any of the data below was collected. Holm-Bonferroni correction applied across the full 9-test family.",
        "",
        "## Results",
        "",
        "| test | group A mean | group B mean | t | raw p | holm p | Cohen's d | significant |",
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
            "## Dose-response summary",
            f"N=1: {mean(n1):.4f}",
            f"N=2: 0.0501 (from docs/symbolic_stabilization_identity_experiment.md)",
            f"N=3: {mean(n3):.4f}",
            f"N=4: {mean(per_n_sym0[4]):.4f}",
            f"N=5: {mean(per_n_sym0[5]):.4f}",
            "",
            f"N=4 different from N=3 (corrected): {result_for('N4_vs_N3')['significant']}.",
            f"N=5 different from N=4 (corrected): {result_for('N5_vs_N4')['significant']}.",
            f"N=5 different from N=1 (corrected): {result_for('N5_vs_N1')['significant']}.",
            f"Symmetry holds at N=4 (corrected, expected False): {result_for('symmetry_check_N4')['significant']}.",
            f"Symmetry holds at N=5 (corrected, expected False): {result_for('symmetry_check_N5')['significant']}.",
        ]
    )
    with open(os.path.join(REPORTS_DIR, "symbolic_stabilization_extended_dose_response_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return results


if __name__ == "__main__":
    run()
