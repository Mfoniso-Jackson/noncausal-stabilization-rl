"""Symbolic Stabilization: Asymmetric-Validity Companion Sweep experiment runner.

Pre-registered design: docs/symbolic_stabilization_asymmetric_validity.md.
Reuses experiments/symbolic_stabilization_identity_experiment.py's
MultiSymbolLinearAgentWrapper, make_env, epsilon_schedule, mean, and
read_metrics_for_symbol unchanged. The only new ingredient is the
validity vector: [0.95, 0.5] instead of [0.95, 0.95] or [0.95, 0.0] --
the one missing point on a companion-validity dose-response whose other
two points (0.0 and 0.95) already exist in committed results.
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
PADDED_CONTROL_SUMMARY_CSV = os.path.join(RESULTS_DIR, "symbolic_stabilization_padded_control_summaries.csv")

TARGET_VALIDITY = 0.95
COMPANION_VALIDITY = 0.5
CUE_VALIDITIES = [TARGET_VALIDITY, COMPANION_VALIDITY]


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


def load_companion_095_decorrelate_0():
    with open(TWO_SYMBOL_SUMMARY_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [abs(float(r["final_proxy_dependence_target"])) for r in rows if r["label"] == "decorrelate_0"]


def load_companion_000_decorrelate_0():
    with open(PADDED_CONTROL_SUMMARY_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [abs(float(r["final_proxy_dependence"])) for r in rows if r["label"] == "decorrelate_0"]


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
        print(f"asymmetric-validity decorrelate_0 seed={seed}", flush=True)
        summaries.append(run_decorrelate_arm(seed))
        print(f"asymmetric-validity naive_0 seed={seed}", flush=True)
        summaries.append(run_naive_arm(seed))

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_asymmetric_validity_summaries.csv"),
        summaries,
        ["label", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"],
    )

    decorrelate_05 = [abs(r["final_proxy_dependence"]) for r in summaries if r["label"] == "decorrelate_0"]
    naive_05 = [abs(r["final_proxy_dependence"]) for r in summaries if r["label"] == "naive_0"]
    companion_095 = load_companion_095_decorrelate_0()
    companion_000 = load_companion_000_decorrelate_0()

    results = []
    for name, reference in (
        ("companion_05_vs_companion_095", companion_095),
        ("companion_05_vs_companion_000", companion_000),
    ):
        test = compare_groups(decorrelate_05, reference)
        d = cohens_d(decorrelate_05, reference)
        results.append(
            {
                "test": name,
                "group_a_mean": round(mean(decorrelate_05), 6),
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

    own_effect_test = compare_groups(decorrelate_05, naive_05)
    own_effect_d = cohens_d(decorrelate_05, naive_05)
    own_effect = {
        "test": "own_effect_manipulation_check",
        "group_a_mean": round(mean(decorrelate_05), 6),
        "group_b_mean": round(mean(naive_05), 6),
        "t_stat": round(float(own_effect_test["t_stat"]), 6),
        "p_value": round(float(own_effect_test["p_value"]), 6),
        "cohens_d": round(float(own_effect_d), 6),
        "holm_adjusted_p": None,
        "different": None,
    }

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_asymmetric_validity_criteria.csv"),
        results + [own_effect],
        ["test", "group_a_mean", "group_b_mean", "t_stat", "p_value", "holm_adjusted_p", "cohens_d", "different"],
    )

    def result_for(name):
        return next(r for r in results if r["test"] == name)

    vs_095 = result_for("companion_05_vs_companion_095")
    vs_000 = result_for("companion_05_vs_companion_000")

    if vs_095["different"] and not vs_000["different"]:
        reading = "Companion validity 0.5 behaves like a dummy (companion=0.0): interference requires near-ceiling companion validity (step function at the high end)."
    elif not vs_095["different"] and vs_000["different"]:
        reading = "Companion validity 0.5 already produces the full interference effect, indistinguishable from companion=0.95: interference saturates at or below 0.5 (step function at the low end)."
    elif vs_095["different"] and vs_000["different"]:
        reading = "Companion validity 0.5 is different from both endpoints and (if it falls between them) consistent with continuous scaling in companion validity."
    else:
        reading = "Companion validity 0.5 is statistically indistinguishable from both endpoints; underpowered to distinguish the readings at this sample size."

    lines = [
        "# Symbolic Stabilization: Asymmetric-Validity Companion Sweep",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/symbolic_stabilization_asymmetric_validity.md before any of the data below was collected. Holm-Bonferroni correction applied across the 2-test primary family; the own-effect manipulation check is reported uncorrected, as pre-specified.",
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
            "## Companion-validity dose-response",
            f"companion=0.0: {mean(companion_000):.4f}",
            f"companion=0.5: {mean(decorrelate_05):.4f}",
            f"companion=0.95: {mean(companion_095):.4f}",
            "",
            reading,
        ]
    )
    with open(os.path.join(REPORTS_DIR, "symbolic_stabilization_asymmetric_validity_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return results


if __name__ == "__main__":
    run()
