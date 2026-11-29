"""Symbolic Stabilization: Padded-Shape Control experiment runner.

Pre-registered design: docs/symbolic_stabilization_padded_control.md.
Reuses env/multi_symbol_cue_validity_env.py::MultiSymbolCueValidityEnv and
experiments/symbolic_stabilization_identity_experiment.py's
MultiSymbolLinearAgentWrapper, probe/metric functions, and hyperparameters
unchanged. The only new ingredient is the validity vector: [0.95, 0.0]
instead of [0.95, 0.95] -- a genuinely uninformative second symbol,
present and observed but carrying no predictive information, to test
whether the shrinkage found in the real two-symbol experiment reproduces
from shape (feature/action count) alone.
"""

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.stats import compare_groups, cohens_d
from experiments.symbolic_stabilization_identity_experiment import (
    ACQUISITION_EPISODES,
    BLOCK_SIZE,
    NUM_BLOCKS,
    SEEDS,
    INTERVENTION_EPSILON,
    MultiSymbolLinearAgentWrapper,
    epsilon_schedule,
    make_env,
    mean,
    read_metrics_for_symbol,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")
IDENTITY_SUMMARY_CSV = os.path.join(RESULTS_DIR, "symbolic_stabilization_identity_summaries.csv")
SINGLE_SYMBOL_SUMMARY_CSV = os.path.join(RESULTS_DIR, "cue_validity_proxy_dependence_summaries.csv")

REAL_SYMBOL_VALIDITY = 0.95
DUMMY_SYMBOL_VALIDITY = 0.0


def run_decorrelate_arm(seed):
    env = make_env([REAL_SYMBOL_VALIDITY, DUMMY_SYMBOL_VALIDITY], seed)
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
    env = make_env([REAL_SYMBOL_VALIDITY, DUMMY_SYMBOL_VALIDITY], seed)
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


def load_identity_decorrelate_0():
    with open(IDENTITY_SUMMARY_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [abs(float(r["final_proxy_dependence_target"])) for r in rows if r["label"] == "decorrelate_0"]


def load_single_symbol_decorrelate():
    expected_label = f"v{REAL_SYMBOL_VALIDITY}_decorrelate"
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
        print(f"padded-control decorrelate_0 seed={seed}", flush=True)
        summaries.append(run_decorrelate_arm(seed))
        print(f"padded-control naive_0 seed={seed}", flush=True)
        summaries.append(run_naive_arm(seed))

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_padded_control_summaries.csv"),
        summaries,
        ["label", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"],
    )

    padded_decorrelate = [abs(r["final_proxy_dependence"]) for r in summaries if r["label"] == "decorrelate_0"]
    padded_naive = [abs(r["final_proxy_dependence"]) for r in summaries if r["label"] == "naive_0"]
    two_symbol_decorrelate = load_identity_decorrelate_0()
    single_symbol_decorrelate = load_single_symbol_decorrelate()

    results = []

    test_vs_two_symbol = compare_groups(padded_decorrelate, two_symbol_decorrelate)
    d_vs_two_symbol = cohens_d(padded_decorrelate, two_symbol_decorrelate)
    results.append(
        {
            "test": "padded_vs_two_symbol_both_valid",
            "group_a_mean": round(mean(padded_decorrelate), 6),
            "group_b_mean": round(mean(two_symbol_decorrelate), 6),
            "t_stat": round(float(test_vs_two_symbol["t_stat"]), 6),
            "p_value": round(float(test_vs_two_symbol["p_value"]), 6),
            "cohens_d": round(float(d_vs_two_symbol), 6),
        }
    )

    test_vs_single = compare_groups(padded_decorrelate, single_symbol_decorrelate)
    d_vs_single = cohens_d(padded_decorrelate, single_symbol_decorrelate)
    results.append(
        {
            "test": "padded_vs_single_symbol_baseline",
            "group_a_mean": round(mean(padded_decorrelate), 6),
            "group_b_mean": round(mean(single_symbol_decorrelate), 6),
            "t_stat": round(float(test_vs_single["t_stat"]), 6),
            "p_value": round(float(test_vs_single["p_value"]), 6),
            "cohens_d": round(float(d_vs_single), 6),
        }
    )

    adjusted = holm_bonferroni([r["p_value"] for r in results])
    for r, adj in zip(results, adjusted):
        r["holm_adjusted_p"] = round(adj, 6)
        r["different"] = bool(adj < 0.05)

    # Secondary, uncorrected manipulation check.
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
        os.path.join(RESULTS_DIR, "symbolic_stabilization_padded_control_criteria.csv"),
        results + [own_effect],
        ["test", "group_a_mean", "group_b_mean", "t_stat", "p_value", "holm_adjusted_p", "cohens_d", "different"],
    )

    def result_for(name):
        return next(r for r in results if r["test"] == name)

    vs_two_symbol = result_for("padded_vs_two_symbol_both_valid")
    vs_single = result_for("padded_vs_single_symbol_baseline")

    if vs_two_symbol["different"] and not vs_single["different"]:
        reading = "Padding alone does NOT reproduce the shrinkage: the real two-symbol experiment's effect requires a genuinely informative second symbol."
    elif not vs_two_symbol["different"] and vs_single["different"]:
        reading = "Padding alone DOES reproduce the shrinkage: the real two-symbol experiment's effect is consistent with a shape/exploration-dilution artifact, not symbol-specific interference."
    else:
        reading = "Neither clean story holds (or both comparisons agree in an unexpected way); reported as-is, not forced into either reading."

    lines = [
        "# Symbolic Stabilization: Padded-Shape Control",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/symbolic_stabilization_padded_control.md before any of the data below was collected. Holm-Bonferroni correction applied across the 2-test primary family; the own-effect manipulation check is reported uncorrected, as pre-specified.",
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

    lines.extend(
        [
            "",
            "## Verdict",
            f"Padded (dummy second symbol) decorrelate_0 mean: {mean(padded_decorrelate):.4f}.",
            f"Two-symbol-both-valid decorrelate_0 mean (for reference): {mean(two_symbol_decorrelate):.4f}.",
            f"Single-symbol baseline decorrelate mean (for reference): {mean(single_symbol_decorrelate):.4f}.",
            "",
            reading,
        ]
    )
    with open(os.path.join(REPORTS_DIR, "symbolic_stabilization_padded_control_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return results


if __name__ == "__main__":
    run()
