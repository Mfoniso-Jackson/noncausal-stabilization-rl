"""Symbolic Stabilization: Three-Symbol Dose-Response experiment runner.

Pre-registered design: docs/symbolic_stabilization_three_symbol_experiment.md.
Reuses experiments/symbolic_stabilization_identity_experiment.py's
MultiSymbolLinearAgentWrapper, make_env, epsilon_schedule, mean, and
read_metrics_for_symbol unchanged (all already N-agnostic -- confirmed by
inspection: they operate on env.num_symbols/env.available_actions()
directly, with no hardcoded symbol count). Only the run_decorrelate_arm/
run_naive_arm functions are new, generalized to record every symbol's
proxy_dependence (not just a single "other" symbol) for N=3.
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
TWO_SYMBOL_SUMMARY_CSV = os.path.join(RESULTS_DIR, "symbolic_stabilization_identity_summaries.csv")
SINGLE_SYMBOL_SUMMARY_CSV = os.path.join(RESULTS_DIR, "cue_validity_proxy_dependence_summaries.csv")

VALIDITY = 0.95
NUM_SYMBOLS = 3


def run_decorrelate_arm(target_symbol, seed):
    env = make_env([VALIDITY] * NUM_SYMBOLS, seed)
    agent = MultiSymbolLinearAgentWrapper(seed, env.feature_dim, env.action_count)
    for epsilon in epsilon_schedule(ACQUISITION_EPISODES):
        agent.train_episode(env, epsilon)
    acq_deps = [read_metrics_for_symbol(agent, env, s)[1] for s in range(NUM_SYMBOLS)]

    env.decorrelate(symbol_id=target_symbol)
    for _ in range(NUM_BLOCKS):
        for _ in range(BLOCK_SIZE):
            agent.train_episode(env, INTERVENTION_EPSILON)
    final_deps = [read_metrics_for_symbol(agent, env, s)[1] for s in range(NUM_SYMBOLS)]

    row = {
        "label": f"decorrelate_{target_symbol}",
        "target_symbol": target_symbol,
        "seed": seed,
    }
    for s in range(NUM_SYMBOLS):
        row[f"acquisition_proxy_dependence_{s}"] = round(acq_deps[s], 6)
        row[f"final_proxy_dependence_{s}"] = round(final_deps[s], 6)
    return row


def run_naive_arm(target_symbol, seed):
    env = make_env([VALIDITY] * NUM_SYMBOLS, seed)
    env.decorrelate(symbol_id=target_symbol)
    agent = MultiSymbolLinearAgentWrapper(seed + 1_000_000, env.feature_dim, env.action_count)
    for _ in range(NUM_BLOCKS):
        for _ in range(BLOCK_SIZE):
            agent.train_episode(env, INTERVENTION_EPSILON)
    final_deps = [read_metrics_for_symbol(agent, env, s)[1] for s in range(NUM_SYMBOLS)]

    row = {
        "label": f"naive_{target_symbol}",
        "target_symbol": target_symbol,
        "seed": seed,
    }
    for s in range(NUM_SYMBOLS):
        row[f"acquisition_proxy_dependence_{s}"] = None
        row[f"final_proxy_dependence_{s}"] = round(final_deps[s], 6)
    return row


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


def own_symbol_values(summaries, label, symbol):
    return [abs(r[f"final_proxy_dependence_{symbol}"]) for r in summaries if r["label"] == label]


def load_two_symbol_decorrelate_0():
    with open(TWO_SYMBOL_SUMMARY_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [abs(float(r["final_proxy_dependence_target"])) for r in rows if r["label"] == "decorrelate_0"]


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

    for target_symbol in range(NUM_SYMBOLS):
        for seed in SEEDS:
            print(f"three-symbol decorrelate_{target_symbol} seed={seed}", flush=True)
            summaries.append(run_decorrelate_arm(target_symbol, seed))
            print(f"three-symbol naive_{target_symbol} seed={seed}", flush=True)
            summaries.append(run_naive_arm(target_symbol, seed))

    fieldnames = ["label", "target_symbol", "seed"]
    for s in range(NUM_SYMBOLS):
        fieldnames += [f"acquisition_proxy_dependence_{s}", f"final_proxy_dependence_{s}"]
    write_csv(os.path.join(RESULTS_DIR, "symbolic_stabilization_three_symbol_summaries.csv"), summaries, fieldnames)

    results = []

    # 1. Own-effect replication, one per symbol.
    own_decorrelate = {}
    for s in range(NUM_SYMBOLS):
        decorrelate = own_symbol_values(summaries, f"decorrelate_{s}", s)
        naive = own_symbol_values(summaries, f"naive_{s}", s)
        own_decorrelate[s] = decorrelate
        test = compare_groups(decorrelate, naive)
        d = cohens_d(decorrelate, naive)
        results.append(
            {
                "test": f"own_effect_symbol_{s}",
                "group_a_mean": round(mean(decorrelate), 6),
                "group_b_mean": round(mean(naive), 6),
                "t_stat": round(float(test["t_stat"]), 6),
                "p_value": round(float(test["p_value"]), 6),
                "cohens_d": round(float(d), 6),
            }
        )

    # 2. Dose-response: N=3 vs N=2 (symbol 0).
    two_symbol = load_two_symbol_decorrelate_0()
    test = compare_groups(own_decorrelate[0], two_symbol)
    d = cohens_d(own_decorrelate[0], two_symbol)
    results.append(
        {
            "test": "three_symbol_vs_two_symbol",
            "group_a_mean": round(mean(own_decorrelate[0]), 6),
            "group_b_mean": round(mean(two_symbol), 6),
            "t_stat": round(float(test["t_stat"]), 6),
            "p_value": round(float(test["p_value"]), 6),
            "cohens_d": round(float(d), 6),
        }
    )

    # 3. Dose-response: N=3 vs N=1 (single-symbol baseline).
    single_symbol = load_single_symbol_decorrelate()
    test = compare_groups(own_decorrelate[0], single_symbol)
    d = cohens_d(own_decorrelate[0], single_symbol)
    results.append(
        {
            "test": "three_symbol_vs_single_symbol",
            "group_a_mean": round(mean(own_decorrelate[0]), 6),
            "group_b_mean": round(mean(single_symbol), 6),
            "t_stat": round(float(test["t_stat"]), 6),
            "p_value": round(float(test["p_value"]), 6),
            "cohens_d": round(float(d), 6),
        }
    )

    # 4. Symmetry: all 3 pairwise comparisons among symbols 0, 1, 2.
    for a, b in ((0, 1), (0, 2), (1, 2)):
        test = compare_groups(own_decorrelate[a], own_decorrelate[b])
        d = cohens_d(own_decorrelate[a], own_decorrelate[b])
        results.append(
            {
                "test": f"symmetry_check_symbol{a}_vs_symbol{b}",
                "group_a_mean": round(mean(own_decorrelate[a]), 6),
                "group_b_mean": round(mean(own_decorrelate[b]), 6),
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
        os.path.join(RESULTS_DIR, "symbolic_stabilization_three_symbol_criteria.csv"),
        results,
        ["test", "group_a_mean", "group_b_mean", "t_stat", "p_value", "holm_adjusted_p", "cohens_d", "significant"],
    )

    def result_for(name):
        return next(r for r in results if r["test"] == name)

    lines = [
        "# Symbolic Stabilization: Three-Symbol Dose-Response",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/symbolic_stabilization_three_symbol_experiment.md before any of the data below was collected. Holm-Bonferroni correction applied across the full 8-test family.",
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

    n1 = mean(single_symbol)
    n2 = mean(two_symbol)
    n3 = mean(own_decorrelate[0])
    vs2 = result_for("three_symbol_vs_two_symbol")
    vs1 = result_for("three_symbol_vs_single_symbol")

    lines.extend(
        [
            "",
            "## Dose-response summary",
            f"N=1 (single symbol): {n1:.4f}",
            f"N=2 (one other valid symbol): {n2:.4f}",
            f"N=3 (two other valid symbols): {n3:.4f}",
            "",
            f"N=3 different from N=2 (corrected): {vs2['significant']}.",
            f"N=3 different from N=1 (corrected): {vs1['significant']}.",
            f"Symmetry holds across all three symbols (corrected, expected all False): "
            f"{[result_for(f'symmetry_check_symbol{a}_vs_symbol{b}')['significant'] for a, b in ((0,1),(0,2),(1,2))]}.",
        ]
    )
    with open(os.path.join(REPORTS_DIR, "symbolic_stabilization_three_symbol_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return results


if __name__ == "__main__":
    run()
