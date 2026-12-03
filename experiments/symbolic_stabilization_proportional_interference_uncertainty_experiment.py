"""Symbolic Stabilization: A Properly-Powered Test of Proportional
Interference Under Uncertainty (S20), experiment runner.

Pre-registered design:
docs/symbolic_stabilization_proportional_interference_uncertainty.md.
Reuses experiments/symbolic_stabilization_identity_experiment.py's
MultiSymbolLinearAgentWrapper, make_env, epsilon_schedule,
read_metrics_for_symbol, and mean unchanged. All four cells (N in {1,2}
x noise in {0.0,0.6}) are run fresh at 40 seeds each, deliberately not
reusing Section 7.9's already-committed cells (several of which are
load-bearing calibration targets used elsewhere in this report).
"""

import csv
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.stats import compare_groups, cohens_d
from experiments.symbolic_stabilization_identity_experiment import (
    ACQUISITION_EPISODES,
    BLOCK_SIZE,
    INTERVENTION_EPSILON,
    NUM_BLOCKS,
    MultiSymbolLinearAgentWrapper,
    epsilon_schedule,
    make_env,
    mean,
    read_metrics_for_symbol,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")

VALIDITY = 0.95
NOISE_LEVELS = [0.0, 0.6]
N_VALUES = [1, 2]
SEEDS = list(range(40))

CHECKPOINT_PATH = os.path.join(RESULTS_DIR, "symbolic_stabilization_proportional_interference_uncertainty_checkpoint.csv")
CHECKPOINT_FIELDNAMES = ["label", "num_symbols", "reward_noise", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"]


def make_noisy_env(num_symbols, reward_noise, seed):
    env = make_env([VALIDITY] * num_symbols, seed)
    env.reward_noise = reward_noise
    return env


def run_decorrelate_arm(num_symbols, reward_noise, seed):
    env = make_noisy_env(num_symbols, reward_noise, seed)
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
        "num_symbols": num_symbols,
        "reward_noise": reward_noise,
        "seed": seed,
        "acquisition_proxy_dependence": round(acq_dep, 6),
        "final_proxy_dependence": round(final_dep, 6),
    }


def run_naive_arm(num_symbols, reward_noise, seed):
    env = make_noisy_env(num_symbols, reward_noise, seed)
    env.decorrelate(symbol_id=0)
    agent = MultiSymbolLinearAgentWrapper(seed + 1_000_000, env.feature_dim, env.action_count)
    for _ in range(NUM_BLOCKS):
        for _ in range(BLOCK_SIZE):
            agent.train_episode(env, INTERVENTION_EPSILON)
    _, final_dep = read_metrics_for_symbol(agent, env, 0)
    return {
        "label": "naive_0",
        "num_symbols": num_symbols,
        "reward_noise": reward_noise,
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


def bootstrap_ratio_diff_ci(n1_noise0, n2_noise0, n1_noise6, n2_noise6, n_resamples=10000, confidence=0.95, seed=0):
    """Nonparametric bootstrap CI for the difference between two
    independent retention ratios (ratio = mean(n2)/mean(n1)),
    resampling each of the four underlying groups independently with
    replacement. Mirrors analysis/stats.py's bootstrap_diff_ci, extended
    to a difference-of-ratios rather than a difference-of-means, since
    no existing helper computes this quantity."""
    groups = [list(n1_noise0), list(n2_noise0), list(n1_noise6), list(n2_noise6)]
    sizes = [len(g) for g in groups]
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_resamples):
        resamples = [[g[rng.randrange(n)] for _ in range(n)] for g, n in zip(groups, sizes)]
        ratio0 = (sum(resamples[1]) / sizes[1]) / (sum(resamples[0]) / sizes[0])
        ratio6 = (sum(resamples[3]) / sizes[3]) / (sum(resamples[2]) / sizes[2])
        diffs.append(ratio6 - ratio0)
    diffs.sort()
    lo_idx = int((1 - confidence) / 2 * n_resamples)
    hi_idx = int((1 + confidence) / 2 * n_resamples) - 1
    point_ratio0 = (sum(groups[1]) / sizes[1]) / (sum(groups[0]) / sizes[0])
    point_ratio6 = (sum(groups[3]) / sizes[3]) / (sum(groups[2]) / sizes[2])
    return diffs[lo_idx], diffs[hi_idx], point_ratio6 - point_ratio0, point_ratio0, point_ratio6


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


def load_checkpoint():
    if not os.path.exists(CHECKPOINT_PATH):
        return []
    with open(CHECKPOINT_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["num_symbols"] = int(r["num_symbols"])
        r["reward_noise"] = float(r["reward_noise"])
        r["seed"] = int(r["seed"])
        r["acquisition_proxy_dependence"] = float(r["acquisition_proxy_dependence"]) if r["acquisition_proxy_dependence"] not in ("", "None") else None
        r["final_proxy_dependence"] = float(r["final_proxy_dependence"])
    return rows


def append_checkpoint(row):
    is_new = not os.path.exists(CHECKPOINT_PATH)
    with open(CHECKPOINT_PATH, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CHECKPOINT_FIELDNAMES)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def values_for(summaries, num_symbols, reward_noise, label):
    return [abs(r["final_proxy_dependence"]) for r in summaries if r["num_symbols"] == num_symbols and r["reward_noise"] == reward_noise and r["label"] == label]


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    done = load_checkpoint()
    done_keys = {(r["label"], r["num_symbols"], r["reward_noise"], r["seed"]) for r in done}
    summaries = list(done)

    for num_symbols in N_VALUES:
        for noise in NOISE_LEVELS:
            for seed in SEEDS:
                key_d = ("decorrelate_0", num_symbols, noise, seed)
                if key_d not in done_keys:
                    print(f"proportional-interference N={num_symbols} noise={noise} decorrelate_0 seed={seed}", flush=True)
                    row = run_decorrelate_arm(num_symbols, noise, seed)
                    append_checkpoint(row)
                    summaries.append(row)
                key_n = ("naive_0", num_symbols, noise, seed)
                if key_n not in done_keys:
                    print(f"proportional-interference N={num_symbols} noise={noise} naive_0 seed={seed}", flush=True)
                    row = run_naive_arm(num_symbols, noise, seed)
                    append_checkpoint(row)
                    summaries.append(row)

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_proportional_interference_uncertainty_summaries.csv"),
        summaries,
        CHECKPOINT_FIELDNAMES,
    )

    n1_noise0_d = values_for(summaries, 1, 0.0, "decorrelate_0")
    n1_noise0_n = values_for(summaries, 1, 0.0, "naive_0")
    n2_noise0_d = values_for(summaries, 2, 0.0, "decorrelate_0")
    n2_noise0_n = values_for(summaries, 2, 0.0, "naive_0")
    n1_noise6_d = values_for(summaries, 1, 0.6, "decorrelate_0")
    n1_noise6_n = values_for(summaries, 1, 0.6, "naive_0")
    n2_noise6_d = values_for(summaries, 2, 0.6, "decorrelate_0")
    n2_noise6_n = values_for(summaries, 2, 0.6, "naive_0")

    results = []
    uncorrected = []

    diff_a, diff_b, z, p = difference_in_differences(n1_noise0_d, n2_noise0_d, n1_noise6_d, n2_noise6_d)
    results.append({"test": "absolute_DiD_replication", "group_a_mean": round(diff_a, 6), "group_b_mean": round(diff_b, 6), "stat": round(float(z), 6), "p_value": round(float(p), 6)})

    boot_lo, boot_hi, point_diff, ratio0, ratio6 = bootstrap_ratio_diff_ci(n1_noise0_d, n2_noise0_d, n1_noise6_d, n2_noise6_d)
    boot_significant = bool(boot_lo > 0 or boot_hi < 0)
    results.append({"test": "S20_proportional_bootstrap", "group_a_mean": round(ratio0, 6), "group_b_mean": round(ratio6, 6), "stat": round(point_diff, 6), "p_value": None, "bootstrap_lo": round(boot_lo, 6), "bootstrap_hi": round(boot_hi, 6), "bootstrap_significant": boot_significant})

    for name, dec, nai in (
        ("N1_noise0_own_effect", n1_noise0_d, n1_noise0_n),
        ("N1_noise6_own_effect", n1_noise6_d, n1_noise6_n),
        ("N2_noise0_own_effect", n2_noise0_d, n2_noise0_n),
        ("N2_noise6_own_effect", n2_noise6_d, n2_noise6_n),
    ):
        test = compare_groups(dec, nai)
        d = cohens_d(dec, nai)
        uncorrected.append({"test": name, "group_a_mean": round(mean(dec), 6), "group_b_mean": round(mean(nai), 6), "stat": round(float(test["t_stat"]), 6), "p_value": round(float(test["p_value"]), 6), "cohens_d": round(float(d), 6)})

    # Holm correction applies to the two tests that have a classical p-value (test 1);
    # test 2's significance is read directly from its bootstrap CI (no p-value to correct),
    # but is reported in the same corrected-family table for consistency with this
    # pre-registration's 2-test primary family.
    pvals_for_holm = [results[0]["p_value"], 0.0 if results[1]["bootstrap_significant"] else 1.0]
    adjusted = holm_bonferroni(pvals_for_holm)
    results[0]["holm_adjusted_p"] = round(adjusted[0], 6)
    results[0]["significant"] = bool(adjusted[0] < 0.05)
    results[1]["significant"] = results[1]["bootstrap_significant"]
    for r in uncorrected:
        r["holm_adjusted_p"] = None
        r["significant"] = None

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_proportional_interference_uncertainty_criteria.csv"),
        [
            {"test": r["test"], "group_a_mean": r["group_a_mean"], "group_b_mean": r["group_b_mean"], "stat": r["stat"], "p_value": r.get("p_value"), "holm_adjusted_p": r.get("holm_adjusted_p"), "significant": r["significant"]}
            for r in results
        ]
        + [{"test": r["test"], "group_a_mean": r["group_a_mean"], "group_b_mean": r["group_b_mean"], "stat": r["stat"], "p_value": r["p_value"], "holm_adjusted_p": None, "significant": None} for r in uncorrected],
        ["test", "group_a_mean", "group_b_mean", "stat", "p_value", "holm_adjusted_p", "significant"],
    )

    did_result = results[0]
    boot_result = results[1]

    if did_result["significant"] and boot_result["significant"]:
        reading = "S20 supported: uncertainty modulates interference in both absolute and proportional terms -- the retention ratio itself differs significantly by noise level"
    elif did_result["significant"] and not boot_result["significant"]:
        reading = "S20 not supported in proportional terms, confirming Section 7.9's exploratory suggestion with real power: the proportional cost of interference is statistically indistinguishable across noise levels; the absolute effect is adequately explained by noise's already-established effect on the N=1 baseline"
    else:
        reading = "the absolute DiD did not replicate at higher power -- requires diagnosis before interpreting the proportional test"

    lines = [
        "# Symbolic Stabilization: A Properly-Powered Test of Proportional Interference Under Uncertainty (S20)",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/symbolic_stabilization_proportional_interference_uncertainty.md before any of the data below was collected. All four cells run fresh at 40 seeds each, deliberately not reusing Section 7.9's committed cells.",
        "",
        "## Primary family",
        "",
        "| test | group A | group B | stat | p / bootstrap CI | holm p | significant |",
        "|---|---:|---:|---:|---|---:|---|",
    ]
    lines.append(f"| {did_result['test']} | {did_result['group_a_mean']:.4f} | {did_result['group_b_mean']:.4f} | {did_result['stat']:.3f} | p={did_result['p_value']:.6f} | {did_result['holm_adjusted_p']:.6f} | {did_result['significant']} |")
    lines.append(f"| {boot_result['test']} | ratio@noise0={boot_result['group_a_mean']:.4f} | ratio@noise0.6={boot_result['group_b_mean']:.4f} | diff={boot_result['stat']:.4f} | CI=[{boot_result['bootstrap_lo']:.4f}, {boot_result['bootstrap_hi']:.4f}] | -- | {boot_result['significant']} |")

    lines.extend(["", "## Secondary (uncorrected manipulation checks)", "", "| test | group A mean | group B mean | stat | raw p | Cohen's d |", "|---|---:|---:|---:|---:|---:|"])
    for r in uncorrected:
        lines.append(f"| {r['test']} | {r['group_a_mean']:.4f} | {r['group_b_mean']:.4f} | {r['stat']:.3f} | {r['p_value']:.4f} | {r['cohens_d']:.3f} |")

    lines.extend(
        [
            "",
            "## Retention ratios (descriptive)",
            "",
            "| noise | N1 | N2 | retention ratio |",
            "|---:|---:|---:|---:|",
            f"| 0.0 | {mean(n1_noise0_d):.4f} | {mean(n2_noise0_d):.4f} | {boot_result['group_a_mean']:.4f} |",
            f"| 0.6 | {mean(n1_noise6_d):.4f} | {mean(n2_noise6_d):.4f} | {boot_result['group_b_mean']:.4f} |",
            "",
            "## Verdict",
            f"Absolute DiD replicates (corrected): {did_result['significant']}.",
            f"Proportional bootstrap test significant: {boot_result['significant']}.",
            f"Reading: {reading}.",
        ]
    )
    with open(os.path.join(REPORTS_DIR, "symbolic_stabilization_proportional_interference_uncertainty_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return results


if __name__ == "__main__":
    run()
