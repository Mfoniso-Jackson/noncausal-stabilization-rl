"""Target-Validity Sweep: Is Interference Monotonic in the Target's
Own Validity? Testing S24, experiment runner.

Pre-registered design:
docs/symbolic_stabilization_target_validity_sweep.md. Adds two interior
target-validity points (0.65, 0.8) to the two already established
(0.5, 0.95; Section 7.22, testing S19), to test whether the interference
effect's magnitude changes monotonically across the ordered range.
Reuses experiments/cue_validity_proxy_dependence_experiment.py's
run_pretrained_arm/run_naive_arm (N=1, already generic over validity)
unchanged, and mirrors
experiments/symbolic_stabilization_target_validity_architecture_experiment.py's
N=2 structure with only the target validity parameterized.
"""

import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.stats import compare_groups, cohens_d
from experiments.cue_validity_proxy_dependence_experiment import (
    run_naive_arm as n1_run_naive_arm,
    run_pretrained_arm as n1_run_pretrained_arm,
)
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
TARGET_VALIDITY_V05_CSV = os.path.join(RESULTS_DIR, "symbolic_stabilization_target_validity_summaries.csv")
IDENTITY_SUMMARY_CSV = os.path.join(RESULTS_DIR, "symbolic_stabilization_identity_summaries.csv")

COMPANION_VALIDITY = 0.95
NEW_TARGET_VALIDITIES = [0.65, 0.8]
ALL_VALIDITIES = [0.5, 0.65, 0.8, 0.95]  # ordered, for the monotonicity test


def run_n2_decorrelate_arm(target_validity, seed):
    env = make_env([target_validity, COMPANION_VALIDITY], seed)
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
        "target_validity": target_validity,
        "seed": seed,
        "acquisition_proxy_dependence": round(acq_dep, 6),
        "final_proxy_dependence": round(final_dep, 6),
    }


def run_n2_naive_arm(target_validity, seed):
    env = make_env([target_validity, COMPANION_VALIDITY], seed)
    env.decorrelate(symbol_id=0)
    agent = MultiSymbolLinearAgentWrapper(seed + 1_000_000, env.feature_dim, env.action_count)
    for _ in range(NUM_BLOCKS):
        for _ in range(BLOCK_SIZE):
            agent.train_episode(env, INTERVENTION_EPSILON)
    _, final_dep = read_metrics_for_symbol(agent, env, 0)
    return {
        "label": "naive_0",
        "target_validity": target_validity,
        "seed": seed,
        "acquisition_proxy_dependence": None,
        "final_proxy_dependence": round(final_dep, 6),
    }


def load_n1(validity):
    with open(SINGLE_SYMBOL_SUMMARY_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    decorrelate = [abs(float(r["final_block_proxy_dependence"])) for r in rows if r["agent_type"] == "linear_raw" and r["label"] == f"v{validity}_decorrelate"]
    naive = [abs(float(r["final_block_proxy_dependence"])) for r in rows if r["agent_type"] == "linear_raw" and r["label"] == f"v{validity}_naive"]
    return decorrelate, naive


def load_n2_v05():
    with open(TARGET_VALIDITY_V05_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    decorrelate = [abs(float(r["final_proxy_dependence"])) for r in rows if r["label"] == "decorrelate_0"]
    naive = [abs(float(r["final_proxy_dependence"])) for r in rows if r["label"] == "naive_0"]
    return decorrelate, naive


def load_n2_v095():
    with open(IDENTITY_SUMMARY_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    decorrelate = [abs(float(r["final_proxy_dependence_target"])) for r in rows if r["label"] == "decorrelate_0"]
    naive = [abs(float(r["final_proxy_dependence_target"])) for r in rows if r["label"] == "naive_0"]
    return decorrelate, naive


def sem(values):
    n = len(values)
    if n <= 1:
        return 0.0
    m = mean(values)
    var = sum((x - m) ** 2 for x in values) / (n - 1)
    return math.sqrt(var / n)


def difference_in_differences(n1_a, n2_a, n1_b, n2_b):
    """Tests whether the N1-to-N2 drop differs between group_a and
    group_b, matching this report's standing DiD convention exactly
    (symbolic_stabilization_target_validity_architecture_experiment.py,
    symbolic_stabilization_rmsprop_isolation_repeat_experiment.py):
    diff = mean(n1) - mean(n2) for each group, DiD = diff_b - diff_a."""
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


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    n1_new_summaries = []
    n2_new_summaries = []
    for validity in NEW_TARGET_VALIDITIES:
        for seed in SEEDS:
            print(f"target-validity-sweep N1 decorrelate v{validity} seed={seed}", flush=True)
            summary, _ = n1_run_pretrained_arm(f"v{validity}_decorrelate", "linear_raw", validity, True, seed)
            n1_new_summaries.append(summary)
            print(f"target-validity-sweep N1 naive v{validity} seed={seed}", flush=True)
            summary, _ = n1_run_naive_arm(f"v{validity}_naive", "linear_raw", validity, seed)
            n1_new_summaries.append(summary)
            print(f"target-validity-sweep N2 decorrelate v{validity} seed={seed}", flush=True)
            n2_new_summaries.append(run_n2_decorrelate_arm(validity, seed))
            print(f"target-validity-sweep N2 naive v{validity} seed={seed}", flush=True)
            n2_new_summaries.append(run_n2_naive_arm(validity, seed))

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_target_validity_sweep_n1_summaries.csv"),
        n1_new_summaries,
        ["label", "agent_type", "validity", "seed", "acquisition_cds", "acquisition_proxy_dependence", "final_block_cds", "final_block_proxy_dependence", "extinction_half_life_blocks"],
    )
    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_target_validity_sweep_n2_summaries.csv"),
        n2_new_summaries,
        ["label", "target_validity", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"],
    )

    def n1_for(validity):
        if validity == 0.5 or validity == 0.95:
            return load_n1(validity)
        decorrelate = [abs(r["final_block_proxy_dependence"]) for r in n1_new_summaries if r["validity"] == validity and r["label"] == f"v{validity}_decorrelate"]
        naive = [abs(r["final_block_proxy_dependence"]) for r in n1_new_summaries if r["validity"] == validity and r["label"] == f"v{validity}_naive"]
        return decorrelate, naive

    def n2_for(validity):
        if validity == 0.5:
            return load_n2_v05()
        if validity == 0.95:
            return load_n2_v095()
        decorrelate = [abs(r["final_proxy_dependence"]) for r in n2_new_summaries if r["target_validity"] == validity and r["label"] == "decorrelate_0"]
        naive = [abs(r["final_proxy_dependence"]) for r in n2_new_summaries if r["target_validity"] == validity and r["label"] == "naive_0"]
        return decorrelate, naive

    drops = {}
    descriptive_rows = []
    own_effect_rows = []
    for validity in ALL_VALIDITIES:
        n1_decorrelate, n1_naive = n1_for(validity)
        n2_decorrelate, n2_naive = n2_for(validity)
        drops[validity] = (n1_decorrelate, n2_decorrelate)
        n1_mean = mean(n1_decorrelate)
        n2_mean = mean(n2_decorrelate)
        descriptive_rows.append(
            {
                "target_validity": validity,
                "n1_mean": round(n1_mean, 6),
                "n2_mean": round(n2_mean, 6),
                "absolute_drop": round(n1_mean - n2_mean, 6),
                "retention_ratio": round(n2_mean / n1_mean, 6) if n1_mean else None,
            }
        )
        if validity in NEW_TARGET_VALIDITIES:
            test = compare_groups(n2_decorrelate, n2_naive)
            d = cohens_d(n2_decorrelate, n2_naive)
            own_effect_rows.append(
                {
                    "target_validity": validity,
                    "decorrelate_mean": round(n2_mean, 6),
                    "naive_mean": round(mean(n2_naive), 6),
                    "t_stat": round(float(test["t_stat"]), 6),
                    "p_value": round(float(test["p_value"]), 6),
                    "cohens_d": round(float(d), 6),
                }
            )

    pair_results = []
    for lo, hi in zip(ALL_VALIDITIES[:-1], ALL_VALIDITIES[1:]):
        lo_n1, lo_n2 = drops[lo]
        hi_n1, hi_n2 = drops[hi]
        drop_lo, drop_hi, z_stat, p_value = difference_in_differences(lo_n1, lo_n2, hi_n1, hi_n2)
        pair_results.append(
            {
                "pair": f"{lo}_vs_{hi}",
                "drop_lo": round(drop_lo, 6),
                "drop_hi": round(drop_hi, 6),
                "z_stat": round(float(z_stat), 6),
                "p_value": round(float(p_value), 6),
            }
        )
    adjusted = holm_bonferroni([r["p_value"] for r in pair_results])
    for r, adj in zip(pair_results, adjusted):
        r["holm_adjusted_p"] = round(adj, 6)
        r["significant"] = bool(adj < 0.05)

    signs = [1 if r["drop_hi"] > r["drop_lo"] else -1 for r in pair_results]
    consistent_direction = len(set(signs)) == 1
    any_significant = any(r["significant"] for r in pair_results)
    monotonic = bool(consistent_direction and any_significant)

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_target_validity_sweep_criteria.csv"),
        pair_results,
        ["pair", "drop_lo", "drop_hi", "z_stat", "p_value", "holm_adjusted_p", "significant"],
    )
    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_target_validity_sweep_descriptive.csv"),
        descriptive_rows,
        ["target_validity", "n1_mean", "n2_mean", "absolute_drop", "retention_ratio"],
    )
    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_target_validity_sweep_own_effect.csv"),
        own_effect_rows,
        ["target_validity", "decorrelate_mean", "naive_mean", "t_stat", "p_value", "cohens_d"],
    )

    lines = [
        "# Target-Validity Sweep (S24)",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/symbolic_stabilization_target_validity_sweep.md before this data was collected. Two new interior target-validity points (0.65, 0.8), companion fixed at 0.95; 0.5 and 0.95 reused unchanged from Sections 7.2/7.22.",
        "",
        "## Descriptive: N1/N2/drop/retention ratio across all four ordered points",
        "",
        "| target validity | N1 | N2 | absolute drop | retention ratio |",
        "|---:|---:|---:|---:|---:|",
    ]
    for r in descriptive_rows:
        lines.append(f"| {r['target_validity']} | {r['n1_mean']:.4f} | {r['n2_mean']:.4f} | {r['absolute_drop']:.4f} | {r['retention_ratio']*100:.1f}% |")
    lines.extend(
        [
            "",
            "## Primary: consecutive-pair DiD on the absolute drop (Holm-corrected, 3 cells)",
            "",
            "| pair | drop (lo) | drop (hi) | z | raw p | holm p | significant |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for r in pair_results:
        lines.append(f"| {r['pair']} | {r['drop_lo']:.4f} | {r['drop_hi']:.4f} | {r['z_stat']:.3f} | {r['p_value']:.4f} | {r['holm_adjusted_p']:.4f} | {r['significant']} |")
    lines.extend(
        [
            "",
            "## Secondary, uncorrected: own-effect checks at the two new validity levels",
            "",
            "| target validity | decorrelate | naive | t | p | Cohen's d |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in own_effect_rows:
        lines.append(f"| {r['target_validity']} | {r['decorrelate_mean']:.4f} | {r['naive_mean']:.4f} | {r['t_stat']:.3f} | {r['p_value']:.4f} | {r['cohens_d']:.3f} |")
    lines.extend(
        [
            "",
            "## Verdict",
            f"Consistent direction across all three consecutive pairs: {consistent_direction}.",
            f"At least one pair survives Holm correction: {any_significant}.",
            f"Monotonic (consistent direction AND at least one significant pair): {monotonic}.",
        ]
    )
    with open(os.path.join(REPORTS_DIR, "symbolic_stabilization_target_validity_sweep_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return pair_results, descriptive_rows


if __name__ == "__main__":
    run()
