"""Symbolic Stabilization: Does the Target Symbol's Own Validity Change
Interference Magnitude? Testing S19, experiment runner.

Pre-registered design:
docs/symbolic_stabilization_target_validity_architecture.md. Reuses
experiments/symbolic_stabilization_identity_experiment.py's
MultiSymbolLinearAgentWrapper, make_env, epsilon_schedule,
read_metrics_for_symbol, and mean unchanged. Only the new target-validity-0.5
condition is run; every other baseline this experiment needs is already
committed and reused via the loaders below.
"""

import csv
import math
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
SINGLE_SYMBOL_SUMMARY_CSV = os.path.join(RESULTS_DIR, "cue_validity_proxy_dependence_summaries.csv")
IDENTITY_SUMMARY_CSV = os.path.join(RESULTS_DIR, "symbolic_stabilization_identity_summaries.csv")

TARGET_VALIDITY = 0.5
COMPANION_VALIDITY = 0.95


def run_decorrelate_arm(seed):
    env = make_env([TARGET_VALIDITY, COMPANION_VALIDITY], seed)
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
    env = make_env([TARGET_VALIDITY, COMPANION_VALIDITY], seed)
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


def load_n1_v05():
    with open(SINGLE_SYMBOL_SUMMARY_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    decorrelate = [abs(float(r["final_block_proxy_dependence"])) for r in rows if r["agent_type"] == "linear_raw" and r["label"] == "v0.5_decorrelate"]
    naive = [abs(float(r["final_block_proxy_dependence"])) for r in rows if r["agent_type"] == "linear_raw" and r["label"] == "v0.5_naive"]
    return decorrelate, naive


def load_n1_v095():
    with open(SINGLE_SYMBOL_SUMMARY_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    decorrelate = [abs(float(r["final_block_proxy_dependence"])) for r in rows if r["agent_type"] == "linear_raw" and r["label"] == "v0.95_decorrelate"]
    naive = [abs(float(r["final_block_proxy_dependence"])) for r in rows if r["agent_type"] == "linear_raw" and r["label"] == "v0.95_naive"]
    return decorrelate, naive


def load_n2_v095():
    with open(IDENTITY_SUMMARY_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    decorrelate = [abs(float(r["final_proxy_dependence_target"])) for r in rows if r["label"] == "decorrelate_0"]
    naive = [abs(float(r["final_proxy_dependence_target"])) for r in rows if r["label"] == "naive_0"]
    return decorrelate, naive


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    summaries = []

    for seed in SEEDS:
        print(f"target-validity decorrelate_0 seed={seed}", flush=True)
        summaries.append(run_decorrelate_arm(seed))
        print(f"target-validity naive_0 seed={seed}", flush=True)
        summaries.append(run_naive_arm(seed))

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_target_validity_summaries.csv"),
        summaries,
        ["label", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"],
    )

    n2_v05_decorrelate = [abs(r["final_proxy_dependence"]) for r in summaries if r["label"] == "decorrelate_0"]
    n2_v05_naive = [abs(r["final_proxy_dependence"]) for r in summaries if r["label"] == "naive_0"]

    n1_v05_decorrelate, n1_v05_naive = load_n1_v05()
    n1_v095_decorrelate, _ = load_n1_v095()
    n2_v095_decorrelate, n2_v095_naive = load_n2_v095()

    results = []
    uncorrected = []

    own_effect_test = compare_groups(n2_v05_decorrelate, n2_v05_naive)
    own_effect_d = cohens_d(n2_v05_decorrelate, n2_v05_naive)
    results.append(
        {
            "test": "N2_v0.5_own_effect",
            "group_a_mean": round(mean(n2_v05_decorrelate), 6),
            "group_b_mean": round(mean(n2_v05_naive), 6),
            "stat": round(float(own_effect_test["t_stat"]), 6),
            "p_value": round(float(own_effect_test["p_value"]), 6),
            "cohens_d": round(float(own_effect_d), 6),
        }
    )

    diff_a, diff_b, z, p = difference_in_differences(n1_v05_decorrelate, n2_v05_decorrelate, n1_v095_decorrelate, n2_v095_decorrelate)
    results.append(
        {
            "test": "S19_DiD_v0.5_vs_v0.95",
            "group_a_mean": round(diff_a, 6),
            "group_b_mean": round(diff_b, 6),
            "stat": round(float(z), 6),
            "p_value": round(float(p), 6),
            "cohens_d": None,
        }
    )

    sanity_test = compare_groups(n2_v05_naive, n2_v095_naive)
    sanity_d = cohens_d(n2_v05_naive, n2_v095_naive)
    uncorrected.append(
        {
            "test": "N2_naive_baseline_sanity_check",
            "group_a_mean": round(mean(n2_v05_naive), 6),
            "group_b_mean": round(mean(n2_v095_naive), 6),
            "stat": round(float(sanity_test["t_stat"]), 6),
            "p_value": round(float(sanity_test["p_value"]), 6),
            "cohens_d": round(float(sanity_d), 6),
        }
    )

    adjusted = holm_bonferroni([r["p_value"] for r in results])
    for r, adj in zip(results, adjusted):
        r["holm_adjusted_p"] = round(adj, 6)
        r["significant"] = bool(adj < 0.05)
    for r in uncorrected:
        r["holm_adjusted_p"] = None
        r["significant"] = None

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_target_validity_criteria.csv"),
        results + uncorrected,
        ["test", "group_a_mean", "group_b_mean", "stat", "p_value", "holm_adjusted_p", "cohens_d", "significant"],
    )

    def result_for(name):
        return next(r for r in results if r["test"] == name)

    own_effect = result_for("N2_v0.5_own_effect")
    did = result_for("S19_DiD_v0.5_vs_v0.95")

    ratio_v05 = mean(n2_v05_decorrelate) / mean(n1_v05_decorrelate)
    ratio_v095 = mean(n2_v095_decorrelate) / mean(n1_v095_decorrelate)

    if not own_effect["significant"]:
        reading = "no own-effect at validity 0.5, so the interference question cannot be meaningfully assessed at this validity level"
    elif did["significant"]:
        reading = f"S19 supported: the absolute N1-to-N2 drop differs between target validity 0.5 and 0.95 (retention ratios {ratio_v05:.3f} vs {ratio_v095:.3f})"
    else:
        reading = f"S19 not supported in absolute-drop terms (retention ratios {ratio_v05:.3f} vs {ratio_v095:.3f}, descriptive only, not separately tested)"

    lines = [
        "# Symbolic Stabilization: Does the Target Symbol's Own Validity Change Interference Magnitude? Testing S19",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/symbolic_stabilization_target_validity_architecture.md before any of the data below was collected. N=1 at both validities, and N=2 at validity 0.95, are reused from already-committed results; only N=2 at validity 0.5 is new data.",
        "",
        "## Primary family (Holm-corrected)",
        "",
        "| test | group A mean | group B mean | stat | raw p | holm p | Cohen's d | significant |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        d_str = f"{r['cohens_d']:.3f}" if r["cohens_d"] is not None else "--"
        lines.append(f"| {r['test']} | {r['group_a_mean']:.4f} | {r['group_b_mean']:.4f} | {r['stat']:.3f} | {r['p_value']:.4f} | {r['holm_adjusted_p']:.4f} | {d_str} | {r['significant']} |")

    lines.extend(["", "## Secondary (uncorrected)", "", "| test | group A mean | group B mean | stat | raw p | Cohen's d |", "|---|---:|---:|---:|---:|---:|"])
    for r in uncorrected:
        lines.append(f"| {r['test']} | {r['group_a_mean']:.4f} | {r['group_b_mean']:.4f} | {r['stat']:.3f} | {r['p_value']:.4f} | {r['cohens_d']:.3f} |")

    lines.extend(
        [
            "",
            "## Dose-response-by-target-validity summary (descriptive)",
            "",
            "| target validity | N1 | N2 | retention ratio |",
            "|---:|---:|---:|---:|",
            f"| 0.5 | {mean(n1_v05_decorrelate):.4f} | {mean(n2_v05_decorrelate):.4f} | {ratio_v05:.4f} |",
            f"| 0.95 | {mean(n1_v095_decorrelate):.4f} | {mean(n2_v095_decorrelate):.4f} | {ratio_v095:.4f} |",
            "",
            "## Verdict",
            f"N=2 own-effect significant at target validity 0.5: {own_effect['significant']}.",
            f"S19_DiD significant (absolute drop differs by target validity): {did['significant']}.",
            f"Reading: {reading}.",
        ]
    )
    with open(os.path.join(REPORTS_DIR, "symbolic_stabilization_target_validity_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return results


if __name__ == "__main__":
    run()
