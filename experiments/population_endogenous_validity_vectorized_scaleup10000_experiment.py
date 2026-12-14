"""Vectorized Population Simulation at Scale: N=10,000 (item 15
continuation), experiment runner.

Pre-registered design:
docs/symbolic_stabilization_population_vectorized_scaleup10000.md,
written and committed before any data below was collected.

Reuses the already-validated batched implementation
(agents/dqn_agent_batched.py::BatchedDQNAgent,
env/cue_validity_env_batched.py::BatchedCueValidityEnv) and the
validation run's own run_interacting/population_mean_proxy_dependence
logic unmodified
(experiments/population_endogenous_validity_vectorized_validation_experiment.py),
changing only POPULATION_SIZE (20 -> 10,000) and the seed range.
"""

import csv
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scipy.stats import f as f_dist

import experiments.population_endogenous_validity_vectorized_validation_experiment as base

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")

POPULATION_SIZE = 10_000
NUM_RUNS = 15

CHECKPOINT = os.path.join(RESULTS_DIR, "population_endogenous_validity_vectorized_scaleup10000_checkpoint.csv")
TRAJ_CHECKPOINT = os.path.join(RESULTS_DIR, "population_endogenous_validity_vectorized_scaleup10000_trajectories.csv")
FIELDNAMES = ["run_index", "seed_base", "acquisition_mean_proxy_dependence", "final_validity"]
TRAJ_FIELDNAMES = ["run_index", "validity_trajectory_json"]

# P1's/P4's own already-published means/SDs, recomputed directly from
# their own committed trajectory checkpoints (both reports state only
# the mean to three decimals) -- quoted here for the report this script
# writes, never read back into the comparison logic itself.
P1_MEAN, P1_SD = 0.340249, 0.009189
P4_MEAN, P4_SD = 0.340121, 0.004607
P4_N = 15  # P4's own run count


def run_interacting_at_scale(seed_base):
    base.POPULATION_SIZE = POPULATION_SIZE
    return base.run_interacting(seed_base)


def load_checkpoint():
    if not os.path.exists(CHECKPOINT):
        return {}
    with open(CHECKPOINT, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {int(r["run_index"]): r for r in rows}


def append_checkpoint(row):
    exists = os.path.exists(CHECKPOINT)
    with open(CHECKPOINT, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def append_traj_checkpoint(run_index, trajectory):
    exists = os.path.exists(TRAJ_CHECKPOINT)
    with open(TRAJ_CHECKPOINT, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TRAJ_FIELDNAMES)
        if not exists:
            writer.writeheader()
        writer.writerow({"run_index": run_index, "validity_trajectory_json": json.dumps(trajectory)})


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def variance_ratio_f_test(var_new, n_new, var_ref, n_ref, predicted_ratio):
    f_stat = (var_new / predicted_ratio) / var_ref
    df1, df2 = n_new - 1, n_ref - 1
    cdf = f_dist.cdf(f_stat, df1, df2)
    p_value = 2 * min(cdf, 1 - cdf)
    return f_stat, p_value


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    ckpt = load_checkpoint()

    print(f"Running batched-implementation interacting arm at N={POPULATION_SIZE}...")
    for i in range(NUM_RUNS):
        if i in ckpt:
            continue
        seed_base = 95_000_000 + i * 100
        trajectory, acq_dep = run_interacting_at_scale(seed_base)
        append_traj_checkpoint(i, trajectory)
        row = {
            "run_index": i,
            "seed_base": seed_base,
            "acquisition_mean_proxy_dependence": round(acq_dep, 6),
            "final_validity": round(trajectory[-1], 6),
        }
        append_checkpoint(row)
        ckpt[i] = row
        print(f"  run {i}: acq_dep={acq_dep:.4f} final_validity={trajectory[-1]:.4f}")

    final_validities = [float(ckpt[i]["final_validity"]) for i in range(NUM_RUNS)]
    new_mean = statistics.mean(final_validities)
    new_sd = statistics.stdev(final_validities)
    new_var = new_sd**2

    rel_error_vs_p1 = abs(new_mean - P1_MEAN) / P1_MEAN
    rel_error_vs_p4 = abs(new_mean - P4_MEAN) / P4_MEAN
    mean_consistent = rel_error_vs_p1 <= 0.10 and rel_error_vs_p4 <= 0.10

    variance_scaling_predicted_ratio = 100 / float(POPULATION_SIZE)
    f_stat, p_value = variance_ratio_f_test(new_var, NUM_RUNS, P4_SD**2, P4_N, variance_scaling_predicted_ratio)
    variance_consistent = p_value >= 0.05

    summary_rows = [
        {
            "population_size": POPULATION_SIZE,
            "num_runs": NUM_RUNS,
            "mean_final_validity": round(new_mean, 6),
            "sd_final_validity": round(new_sd, 6),
            "p1_mean": P1_MEAN,
            "p4_mean": P4_MEAN,
            "relative_error_vs_p1": round(rel_error_vs_p1, 6),
            "relative_error_vs_p4": round(rel_error_vs_p4, 6),
            "mean_consistent_with_mean_field": mean_consistent,
            "variance_predicted_ratio": round(variance_scaling_predicted_ratio, 6),
            "variance_observed_ratio": round(new_var / (P4_SD**2), 6),
            "variance_f_stat": round(f_stat, 6),
            "variance_p_value": round(p_value, 6),
            "variance_consistent_with_1_over_n": variance_consistent,
        }
    ]
    write_csv(
        os.path.join(RESULTS_DIR, "population_endogenous_validity_vectorized_scaleup10000_summaries.csv"),
        summary_rows,
        list(summary_rows[0].keys()),
    )

    lines = [
        "# Vectorized Population Simulation at Scale: N=10,000 (item 15 continuation)",
        "",
        "## Pre-registration",
        "Design and both reading rules were written and committed in "
        "docs/symbolic_stabilization_population_vectorized_scaleup10000.md before this data was collected.",
        "",
        f"Population size: {POPULATION_SIZE} agents/run. Independent runs: {NUM_RUNS} "
        "(fresh, disjoint seeds, seed_base = 95,000,000 + run_index*100). Implementation: "
        "agents/dqn_agent_batched.py::BatchedDQNAgent + env/cue_validity_env_batched.py::BatchedCueValidityEnv "
        "(already validated against P1 at N=20).",
        "",
        "## Primary: mean-field consistency check (descriptive, not a significance test against a null)",
        "",
        f"New mean final-acquisition-round validity: {new_mean:.6f} (SD={new_sd:.6f}, n={NUM_RUNS}).",
        f"P1's own mean (N=20, sequential): {P1_MEAN} -- relative error {rel_error_vs_p1:.4%}.",
        f"P4's own mean (N=100, sequential): {P4_MEAN} -- relative error {rel_error_vs_p4:.4%}.",
        f"**Mean consistent with mean-field convergence (both within 10%): {mean_consistent}**",
        "",
        "## Secondary (pre-registered): variance-scaling F-test vs. P4's own N=100 variance",
        "",
        f"P4's own variance: {P4_SD**2:.8f} (SD={P4_SD}, n={P4_N}). This run's variance: {new_var:.8f} "
        f"(SD={new_sd:.6f}, n={NUM_RUNS}). Predicted ratio (1/N scaling, 100/{POPULATION_SIZE}): "
        f"{variance_scaling_predicted_ratio:.6f}. Observed ratio: {new_var / (P4_SD**2):.6f}.",
        f"F-statistic: {f_stat:.6f}. Two-sided p-value: {p_value:.6f}.",
        f"**Variance consistent with 1/N scaling (p>=0.05): {variance_consistent}**",
        "",
        "## Verdict",
        f"Mean-field consistency: {'CONSISTENT' if mean_consistent else 'NOT CONSISTENT'}.",
        f"Variance-scaling consistency: {'CONSISTENT' if variance_consistent else 'NOT CONSISTENT'}.",
    ]

    with open(
        os.path.join(REPORTS_DIR, "population_endogenous_validity_vectorized_scaleup10000_report.md"), "w", encoding="utf-8"
    ) as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    return mean_consistent, variance_consistent, new_mean, new_sd, final_validities


if __name__ == "__main__":
    run()
