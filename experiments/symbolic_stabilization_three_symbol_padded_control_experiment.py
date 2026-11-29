"""Symbolic Stabilization: Three-Symbol Padded-Shape Control experiment runner.

Pre-registered design: docs/symbolic_stabilization_three_symbol_padded_control.md.
Reuses experiments/symbolic_stabilization_identity_experiment.py's
MultiSymbolLinearAgentWrapper, make_env, epsilon_schedule, mean, and
read_metrics_for_symbol unchanged. The only new ingredient is the
validity vector: [0.95, 0.95, 0.0] instead of [0.95, 0.95, 0.95] -- the
same N=3 shape, but the third symbol carries no information, isolating
the shape contribution to the N=2-to-N=3 shrinkage from the genuine
third-symbol-interference contribution.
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
TWO_SYMBOL_SUMMARY_CSV = os.path.join(RESULTS_DIR, "symbolic_stabilization_identity_summaries.csv")
SINGLE_SYMBOL_SUMMARY_CSV = os.path.join(RESULTS_DIR, "cue_validity_proxy_dependence_summaries.csv")

VALIDITY = 0.95
CUE_VALIDITIES = [VALIDITY, VALIDITY, 0.0]


def run_decorrelate_arm(seed):
    env = make_env(CUE_VALIDITIES, seed)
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
    env = make_env(CUE_VALIDITIES, seed)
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


def load_three_symbol_decorrelate_0():
    with open(THREE_SYMBOL_SUMMARY_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [abs(float(r["final_proxy_dependence_0"])) for r in rows if r["label"] == "decorrelate_0"]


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

    for seed in SEEDS:
        print(f"three-symbol-padded-control decorrelate_0 seed={seed}", flush=True)
        summaries.append(run_decorrelate_arm(seed))
        print(f"three-symbol-padded-control naive_0 seed={seed}", flush=True)
        summaries.append(run_naive_arm(seed))

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_three_symbol_padded_control_summaries.csv"),
        summaries,
        ["label", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"],
    )

    padded_decorrelate = [abs(r["final_proxy_dependence"]) for r in summaries if r["label"] == "decorrelate_0"]
    padded_naive = [abs(r["final_proxy_dependence"]) for r in summaries if r["label"] == "naive_0"]
    three_symbol_true = load_three_symbol_decorrelate_0()
    two_symbol_true = load_two_symbol_decorrelate_0()
    single_symbol = load_single_symbol_decorrelate()

    results = []

    for name, reference in (
        ("padded_vs_true_N3", three_symbol_true),
        ("padded_vs_true_N2", two_symbol_true),
        ("padded_vs_single_symbol_N1", single_symbol),
    ):
        test = compare_groups(padded_decorrelate, reference)
        d = cohens_d(padded_decorrelate, reference)
        results.append(
            {
                "test": name,
                "group_a_mean": round(mean(padded_decorrelate), 6),
                "group_b_mean": round(mean(reference), 6),
                "t_stat": round(float(test["t_stat"]), 6),
                "p_value": round(float(test["p_value"]), 6),
                "cohens_d": round(float(d), 6),
            }
        )

    adjusted = holm_bonferroni([r["p_value"] for r in results])
    for r, adj in zip(results, adjusted):
        r["holm_adjusted_p"] = round(adj, 6)
        r["different"] = bool(adj < 0.05)

    own_effect_test = compare_groups(padded_decorrelate, padded_naive)
    own_effect_d = cohens_d(padded_decorrelate, padded_naive)
    own_effect = {
        "test": "own_effect_manipulation_check",
        "group_a_mean": round(mean(padded_decorrelate), 6),
        "group_b_mean": round(mean(padded_naive), 6),
        "t_stat": round(float(own_effect_test["t_stat"]), 6),
        "p_value": round(float(own_effect_test["p_value"]), 6),
        "cohens_d": round(float(own_effect_d), 6),
        "holm_adjusted_p": None,
        "different": None,
    }

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_three_symbol_padded_control_criteria.csv"),
        results + [own_effect],
        ["test", "group_a_mean", "group_b_mean", "t_stat", "p_value", "holm_adjusted_p", "cohens_d", "different"],
    )

    def result_for(name):
        return next(r for r in results if r["test"] == name)

    vs_n3 = result_for("padded_vs_true_N3")
    vs_n2 = result_for("padded_vs_true_N2")
    vs_n1 = result_for("padded_vs_single_symbol_N1")

    lines = [
        "# Symbolic Stabilization: Three-Symbol Padded-Shape Control",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/symbolic_stabilization_three_symbol_padded_control.md before any of the data below was collected. Holm-Bonferroni correction applied across the 3-test primary family; the own-effect manipulation check is reported uncorrected, as pre-specified.",
        "",
        "## Results",
        "",
        "| test | group A mean | group B mean | t | raw p | holm p | Cohen's d | different |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['test']} | {r['group_a_mean']:.4f} | {r['group_b_mean']:.4f} | "
            f"{r['t_stat']:.3f} | {r['p_value']:.4f} | {r['holm_adjusted_p']:.4f} | {r['cohens_d']:.3f} | {r['different']} |"
        )
    lines.append(
        f"| {own_effect['test']} (uncorrected) | {own_effect['group_a_mean']:.4f} | {own_effect['group_b_mean']:.4f} | "
        f"{own_effect['t_stat']:.3f} | {own_effect['p_value']:.4f} | n/a | {own_effect['cohens_d']:.3f} | n/a |"
    )

    n1 = mean(single_symbol)
    n2 = mean(two_symbol_true)
    n3 = mean(three_symbol_true)
    padded = mean(padded_decorrelate)

    lines.extend(
        [
            "",
            "## Decomposition of the N=2-to-N=3 step",
            f"N=1: {n1:.4f}",
            f"N=2 (true): {n2:.4f}",
            f"N=3 padded (2 valid + 1 dummy): {padded:.4f}",
            f"N=3 (true, all 3 valid): {n3:.4f}",
            "",
            f"Padded different from true N=3 (corrected): {vs_n3['different']}.",
            f"Padded different from true N=2 (corrected): {vs_n2['different']}.",
            f"Padded different from N=1 baseline (corrected): {vs_n1['different']}.",
        ]
    )
    with open(os.path.join(REPORTS_DIR, "symbolic_stabilization_three_symbol_padded_control_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return results


if __name__ == "__main__":
    run()
