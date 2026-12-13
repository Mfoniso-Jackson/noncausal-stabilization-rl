"""Population-Scale Equilibrium-Validity Dose-Response, 25x Population-
Size Scale-Up (P6), experiment runner.

Pre-registered design: docs/symbolic_stabilization_population_scaleup500_equilibrium_validity_dose_response.md.

Identical primary-analysis orchestration logic to
experiments/population_scaleup_equilibrium_validity_dose_response_experiment.py
(P5), with its two imported population modules swapped for new
500-agent counterparts (experiments/population_endogenous_validity_scaleup500_experiment.py,
experiments/population_multisymbol_endogenous_validity_scaleup500_experiment.py).
Adds one new secondary analysis beyond P5's own: a variance-scaling
F-test against P5's own already-published 100-agent sample variances,
read directly from P5's committed checkpoint
(results/population_scaleup_equilibrium_validity_dose_response_checkpoint.csv),
never re-collected.
"""

import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scipy.stats import f as f_dist

from analysis.stats import cohens_d, compare_groups

import experiments.population_endogenous_validity_scaleup500_experiment as n1
import experiments.population_multisymbol_endogenous_validity_scaleup500_experiment as n2
import experiments.population_scaleup_endogenous_validity_experiment as p5_n1

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")

NUM_RUNS = 15
CONDITIONS = ["none", "padded", "half", "real"]
SEED_OFFSETS = {"none": 13_000_000, "padded": 14_000_000, "half": 15_000_000, "real": 16_000_000}
COMPANION_VALIDITY = {"padded": 0.0, "half": 0.5, "real": 0.95}
PUBLISHED_MEANS = {"none": 0.340, "padded": 0.292, "real": 0.162}  # P3's own 20-agent means

P5_CHECKPOINT = os.path.join(RESULTS_DIR, "population_scaleup_equilibrium_validity_dose_response_checkpoint.csv")

CHECKPOINT_PATH = os.path.join(RESULTS_DIR, "population_scaleup500_equilibrium_validity_dose_response_checkpoint.csv")
TRAJ_PATH = os.path.join(RESULTS_DIR, "population_scaleup500_equilibrium_validity_dose_response_trajectories.csv")
CHECKPOINT_FIELDNAMES = ["condition", "run_index", "seed_base", "final_validity", "round55_validity"]
TRAJ_FIELDNAMES = ["condition", "run_index", "trajectory_json"]


def run_acquisition_n1(seed_base):
    envs, agents = n1.make_population(seed_base, n1.V_FLOOR)
    trajectory = []
    current_validity = n1.V_FLOOR
    total_acq_episodes = n1.ACQUISITION_ROUNDS * n1.BLOCK_SIZE
    episode_counter = 0
    for _ in range(n1.ACQUISITION_ROUNDS):
        for env in envs:
            env.cue_validity = current_validity
        epsilons = [n1.epsilon_for_episode(episode_counter + k, total_acq_episodes) for k in range(n1.BLOCK_SIZE)]
        n1.train_round(envs, agents, epsilons)
        episode_counter += n1.BLOCK_SIZE
        reliance = n1.population_mean_proxy_dependence(agents, current_validity)
        trajectory.append(current_validity)
        current_validity = max(0.0, min(n1.V_CEIL, n1.V_FLOOR + n1.K_GAIN * reliance))
    return trajectory


def run_acquisition_n2(seed_base, companion_validity):
    envs, agents = n2.make_population(seed_base, companion_validity)
    trajectory = []
    current_validity = n2.V_FLOOR
    total_acq_episodes = n2.ACQUISITION_ROUNDS * n2.BLOCK_SIZE
    episode_counter = 0
    for _ in range(n2.ACQUISITION_ROUNDS):
        for env in envs:
            env.cue_validities[n2.TARGET_SYMBOL] = current_validity
        epsilons = [n2.epsilon_for_episode(episode_counter + k, total_acq_episodes) for k in range(n2.BLOCK_SIZE)]
        n2.train_round(envs, agents, epsilons)
        episode_counter += n2.BLOCK_SIZE
        reliance = n2.population_mean_proxy_dependence(agents, envs)
        trajectory.append(current_validity)
        current_validity = max(0.0, min(n2.V_CEIL, n2.V_FLOOR + n2.K_GAIN * reliance))
    return trajectory


def load_checkpoint():
    done = set()
    rows = []
    if os.path.exists(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        done = {(r["condition"], r["run_index"]) for r in rows}
    trajectories = {}
    if os.path.exists(TRAJ_PATH):
        with open(TRAJ_PATH, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                trajectories[(r["condition"], r["run_index"])] = json.loads(r["trajectory_json"])
    return done, rows, trajectories


def append_checkpoint(row, trajectory):
    exists = os.path.exists(CHECKPOINT_PATH)
    with open(CHECKPOINT_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CHECKPOINT_FIELDNAMES)
        if not exists:
            writer.writeheader()
        writer.writerow(row)
    traj_exists = os.path.exists(TRAJ_PATH)
    with open(TRAJ_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TRAJ_FIELDNAMES)
        if not traj_exists:
            writer.writeheader()
        writer.writerow({"condition": row["condition"], "run_index": row["run_index"], "trajectory_json": json.dumps(trajectory)})


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def holm_correct(p_values):
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    n = len(p_values)
    holm_p = [None] * n
    running_max = 0.0
    for rank, idx in enumerate(order):
        adjusted = min(1.0, p_values[idx] * (n - rank))
        running_max = max(running_max, adjusted)
        holm_p[idx] = running_max
    return holm_p


def mean(values):
    values = list(values)
    return sum(values) / max(1, len(values))


def variance(values):
    values = list(values)
    m = mean(values)
    return sum((x - m) ** 2 for x in values) / (len(values) - 1)


def load_p5_finals():
    with open(P5_CHECKPOINT, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for condition in CONDITIONS:
        out[condition] = [float(r["final_validity"]) for r in rows if r["condition"] == condition]
    return out


def variance_ratio_f_test(var_500, n_500, var_100, n_100, predicted_ratio):
    """Two-sided F-test of H0: true_var_500 / true_var_100 == predicted_ratio."""
    f_stat = (var_500 / predicted_ratio) / var_100
    df1, df2 = n_500 - 1, n_100 - 1
    cdf = f_dist.cdf(f_stat, df1, df2)
    p_value = 2.0 * min(cdf, 1.0 - cdf)
    return f_stat, p_value


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    done, rows, trajectories = load_checkpoint()

    for condition in CONDITIONS:
        for i in range(NUM_RUNS):
            key = (condition, str(i))
            if key in done:
                continue
            seed_base = SEED_OFFSETS[condition] + i * 100
            print(f"condition={condition} run={i} seed_base={seed_base}", flush=True)
            if condition == "none":
                trajectory = run_acquisition_n1(seed_base)
            else:
                trajectory = run_acquisition_n2(seed_base, COMPANION_VALIDITY[condition])
            row = {
                "condition": condition, "run_index": str(i), "seed_base": str(seed_base),
                "final_validity": round(trajectory[-1], 6),
                "round55_validity": round(trajectory[54], 6),
            }
            append_checkpoint(row, trajectory)
            rows.append(row)
            trajectories[key] = trajectory
            print(f"  final_validity={trajectory[-1]:.4f}", flush=True)

    def finals(condition):
        return [float(r["final_validity"]) for r in rows if r["condition"] == condition]

    condition_finals = {c: finals(c) for c in CONDITIONS}

    # Primary: dose-response replication (identical to P3/P5's own family)
    pairs = [("none", "padded"), ("padded", "half"), ("half", "real")]
    primary_results = []
    for a, b in pairs:
        test = compare_groups(condition_finals[a], condition_finals[b])
        d = cohens_d(condition_finals[a], condition_finals[b])
        primary_results.append({
            "pair": f"{a}_vs_{b}", "mean_a": round(mean(condition_finals[a]), 6),
            "mean_b": round(mean(condition_finals[b]), 6),
            "t_stat": round(float(test["t_stat"]), 6), "p_value": round(float(test["p_value"]), 6),
            "cohens_d": round(float(d), 6),
        })
    holm_p = holm_correct([r["p_value"] for r in primary_results])
    for i, r in enumerate(primary_results):
        r["holm_p"] = round(holm_p[i], 6)
        r["declines"] = bool(r["mean_a"] > r["mean_b"])
        r["survives_correction"] = bool(holm_p[i] < 0.05)
    all_decline = all(r["declines"] for r in primary_results)
    any_survives = any(r["survives_correction"] for r in primary_results)
    if all_decline and any_survives:
        verdict = "MONOTONIC DOSE-RESPONSE"
    elif any_survives or all_decline:
        verdict = "PARTIALLY SUPPORTED"
    else:
        verdict = "NOT SUPPORTED"

    # Secondary (pre-registered): variance-scaling F-test vs. P5's own published N=100 data
    p5_finals = load_p5_finals()
    variance_results = []
    for condition in CONDITIONS:
        var_500 = variance(condition_finals[condition])
        var_100 = variance(p5_finals[condition])
        n_500 = len(condition_finals[condition])
        n_100 = len(p5_finals[condition])
        predicted_ratio = p5_n1.POPULATION_SIZE / float(n1.POPULATION_SIZE)  # 100/500 = 0.2
        f_stat, p_value = variance_ratio_f_test(var_500, n_500, var_100, n_100, predicted_ratio)
        variance_results.append({
            "condition": condition, "var_100": round(var_100, 8), "var_500": round(var_500, 8),
            "observed_ratio": round(var_500 / var_100, 6), "predicted_ratio": round(predicted_ratio, 6),
            "f_stat": round(f_stat, 6), "p_value": round(p_value, 6),
        })
    var_holm_p = holm_correct([r["p_value"] for r in variance_results])
    for i, r in enumerate(variance_results):
        r["holm_p"] = round(var_holm_p[i], 6)
        r["rejects_1_over_n_scaling"] = bool(var_holm_p[i] < 0.05)
    n_reject = sum(1 for r in variance_results if r["rejects_1_over_n_scaling"])
    if n_reject == 0:
        scaling_verdict = "CONSISTENT WITH 1/N SCALING"
    elif n_reject == len(variance_results):
        scaling_verdict = "NOT CONSISTENT WITH 1/N SCALING"
    else:
        scaling_verdict = "PARTIALLY CONSISTENT WITH 1/N SCALING"

    # Descriptive: replication check, stability check, three-point table
    replication_rows = []
    for condition, published in PUBLISHED_MEANS.items():
        new_mean = mean(condition_finals[condition])
        replication_rows.append({
            "condition": condition, "published_mean": published,
            "new_mean": round(new_mean, 6), "difference": round(new_mean - published, 6),
        })

    stability_rows = []
    for condition in CONDITIONS:
        r55 = [float(r["round55_validity"]) for r in rows if r["condition"] == condition]
        r60 = condition_finals[condition]
        diffs = [abs(a - b) for a, b in zip(r60, r55)]
        stability_rows.append({
            "condition": condition, "mean_abs_diff_60_55": round(mean(diffs), 6),
            "min_final": round(min(r60), 6), "mean_final": round(mean(r60), 6), "max_final": round(max(r60), 6),
        })

    write_csv(
        os.path.join(RESULTS_DIR, "population_scaleup500_equilibrium_validity_dose_response_summaries.csv"),
        rows, CHECKPOINT_FIELDNAMES,
    )
    write_csv(
        os.path.join(RESULTS_DIR, "population_scaleup500_equilibrium_validity_dose_response_criteria.csv"),
        primary_results,
        ["pair", "mean_a", "mean_b", "t_stat", "p_value", "cohens_d", "holm_p", "declines", "survives_correction"],
    )
    write_csv(
        os.path.join(RESULTS_DIR, "population_scaleup500_equilibrium_validity_dose_response_variance_scaling.csv"),
        variance_results,
        ["condition", "var_100", "var_500", "observed_ratio", "predicted_ratio", "f_stat", "p_value", "holm_p", "rejects_1_over_n_scaling"],
    )

    lines = [
        "# Population-Scale Equilibrium-Validity Dose-Response, 25x Population-Size Scale-Up (P6)",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/symbolic_stabilization_population_scaleup500_equilibrium_validity_dose_response.md before this data was collected. All data below is freshly collected (500 agents/run, fully disjoint seeds); none of it reuses P1-P5's own already-published runs, except P5's checkpoint, read directly (not re-collected) for the variance-scaling comparison.",
        "",
        "## Primary analysis: consecutive-pair dose-response (Holm-corrected family of 3)",
        "",
        "| pair | mean A | mean B | t | p | Cohen's d | holm p | declines | survives correction |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in primary_results:
        lines.append(
            f"| {r['pair']} | {r['mean_a']:.4f} | {r['mean_b']:.4f} | {r['t_stat']:.3f} | {r['p_value']:.4f} | "
            f"{r['cohens_d']:.3f} | {r['holm_p']:.4f} | {r['declines']} | {r['survives_correction']} |"
        )
    lines.append("")
    lines.append(f"**Verdict: {verdict}**.")
    lines.append("")
    lines.append("## Secondary analysis (pre-registered): variance-scaling F-test vs. P5's published N=100 data (Holm-corrected family of 4)")
    lines.append("")
    lines.append("| condition | Var(N=100) | Var(N=500) | observed ratio | predicted ratio (1/N) | F | p | holm p | rejects 1/N scaling |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in variance_results:
        lines.append(
            f"| {r['condition']} | {r['var_100']:.6f} | {r['var_500']:.6f} | {r['observed_ratio']:.4f} | "
            f"{r['predicted_ratio']:.4f} | {r['f_stat']:.3f} | {r['p_value']:.4f} | {r['holm_p']:.4f} | {r['rejects_1_over_n_scaling']} |"
        )
    lines.append("")
    lines.append(f"**Scaling verdict: {scaling_verdict}**.")
    lines.append("")
    lines.append("## Secondary: replication check against P3's own 20-agent published means (descriptive, not formally tested)")
    lines.append("")
    lines.append("| condition | P3 published mean (20 agents) | new mean (500 agents, 15 fresh runs) | difference |")
    lines.append("|---|---:|---:|---:|")
    for r in replication_rows:
        lines.append(f"| {r['condition']} | {r['published_mean']} | {r['new_mean']:.4f} | {r['difference']:+.4f} |")
    lines.append("")
    lines.append("## Secondary: stability (round 60 vs. round 55) and spread")
    lines.append("")
    lines.append("| condition | mean |round60-round55| | min final | mean final | max final |")
    lines.append("|---|---:|---:|---:|---:|")
    for r in stability_rows:
        lines.append(
            f"| {r['condition']} | {r['mean_abs_diff_60_55']:.4f} | {r['min_final']:.4f} | "
            f"{r['mean_final']:.4f} | {r['max_final']:.4f} |"
        )

    with open(os.path.join(REPORTS_DIR, "population_scaleup500_equilibrium_validity_dose_response_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return verdict, scaling_verdict, primary_results, variance_results, replication_rows, stability_rows


if __name__ == "__main__":
    run()
