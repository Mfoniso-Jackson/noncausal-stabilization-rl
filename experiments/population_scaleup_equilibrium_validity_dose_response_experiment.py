"""Population-Scale Equilibrium-Validity Dose-Response, 5x Population-
Size Scale-Up (P5), experiment runner.

Pre-registered design: docs/symbolic_stabilization_population_scaleup_equilibrium_validity_dose_response.md.

Identical orchestration logic to experiments/population_equilibrium_validity_dose_response_experiment.py
(P3), with its two imported population modules swapped for their
100-agent counterparts (P4's experiments/population_scaleup_endogenous_validity_experiment.py
for the N=1 case, and the new experiments/population_multisymbol_scaleup_endogenous_validity_experiment.py
for the N=2 case). No orchestration code, statistics, or reading rules
are changed from P3's own script -- only which modules are imported and
which seeds/paths are used, following this project's standing
convention of never retroactively editing a closed experiment's runner.
"""

import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.stats import cohens_d, compare_groups

import experiments.population_scaleup_endogenous_validity_experiment as n1
import experiments.population_multisymbol_scaleup_endogenous_validity_experiment as n2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")

NUM_RUNS = 15
CONDITIONS = ["none", "padded", "half", "real"]
SEED_OFFSETS = {"none": 9_000_000, "padded": 10_000_000, "half": 11_000_000, "real": 12_000_000}
COMPANION_VALIDITY = {"padded": 0.0, "half": 0.5, "real": 0.95}
PUBLISHED_MEANS = {"none": 0.340, "padded": 0.292, "real": 0.162}  # P3's own 20-agent means

CHECKPOINT_PATH = os.path.join(RESULTS_DIR, "population_scaleup_equilibrium_validity_dose_response_checkpoint.csv")
TRAJ_PATH = os.path.join(RESULTS_DIR, "population_scaleup_equilibrium_validity_dose_response_trajectories.csv")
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

    scale_invariant = (verdict == "MONOTONIC DOSE-RESPONSE")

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
        os.path.join(RESULTS_DIR, "population_scaleup_equilibrium_validity_dose_response_summaries.csv"),
        rows, CHECKPOINT_FIELDNAMES,
    )
    write_csv(
        os.path.join(RESULTS_DIR, "population_scaleup_equilibrium_validity_dose_response_criteria.csv"),
        primary_results,
        ["pair", "mean_a", "mean_b", "t_stat", "p_value", "cohens_d", "holm_p", "declines", "survives_correction"],
    )

    lines = [
        "# Population-Scale Equilibrium-Validity Dose-Response, 5x Population-Size Scale-Up (P5)",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/symbolic_stabilization_population_scaleup_equilibrium_validity_dose_response.md before this data was collected. All data below is freshly collected (100 agents/run, fully disjoint seeds); none of it reuses P1-P4's own already-published runs.",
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
    scale_text = "SCALE-INVARIANT (matches P3's own verdict)" if scale_invariant else "DOES NOT MATCH P3 -- population-size-sensitive"
    lines.append(f"**Scale-invariance reading: {scale_text}**.")
    lines.append("")
    lines.append("## Secondary: replication check against P3's own 20-agent published means (descriptive, not formally tested)")
    lines.append("")
    lines.append("| condition | P3 published mean (20 agents) | new mean (100 agents, 15 fresh runs) | difference |")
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

    with open(os.path.join(REPORTS_DIR, "population_scaleup_equilibrium_validity_dose_response_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return verdict, scale_invariant, primary_results, replication_rows, stability_rows


if __name__ == "__main__":
    run()
