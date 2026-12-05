"""Symbolic Stabilization: A Higher-Powered Repeat of the RMSprop
Isolation Test (S22) experiment runner.

Pre-registered design: docs/symbolic_stabilization_rmsprop_isolation_repeat.md.
Direct continuation of S17 (docs/symbolic_stabilization_rmsprop_isolation_architecture.md,
Section 7.20), whose formal test against momentum-free SGD narrowly
missed significance at 15 seeds (p=0.0574). This reruns *both* compared
conditions (SGD momentum=0 and RMSprop momentum=0, both already
calibrated by S14/S17's own fixed selection rule -- lr=0.01 and
lr=0.0003 respectively, not recalibrated here) fresh at 40 seeds each,
following the same fix Section 7.23/S20 applied to a different
ambiguous result. Reuses run_decorrelate_arm/run_naive_arm from
experiments/symbolic_stabilization_sgd_calibration_architecture_experiment.py
and experiments/symbolic_stabilization_rmsprop_isolation_architecture_experiment.py
unchanged; linear_raw's own data (for the uncorrected continuity check
only) is reused from its original 15-seed committed summaries.
"""

import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.symbolic_stabilization_sgd_calibration_architecture_experiment import (
    run_decorrelate_arm as sgd_run_decorrelate_arm,
    run_naive_arm as sgd_run_naive_arm,
)
from experiments.symbolic_stabilization_rmsprop_isolation_architecture_experiment import (
    run_decorrelate_arm as rmsprop_run_decorrelate_arm,
    run_naive_arm as rmsprop_run_naive_arm,
)
from experiments.symbolic_stabilization_optimizer_architecture_experiment import (
    load_linear_raw_n1,
    load_linear_raw_n2,
)
from analysis.stats import compare_groups, cohens_d

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")

CHECKPOINT_PATH = os.path.join(RESULTS_DIR, "symbolic_stabilization_rmsprop_isolation_repeat_checkpoint.csv")
CRITERIA_CSV = os.path.join(RESULTS_DIR, "symbolic_stabilization_rmsprop_isolation_repeat_criteria.csv")
REPORT_MD = os.path.join(REPORTS_DIR, "symbolic_stabilization_rmsprop_isolation_repeat_report.md")

VALIDITY = 0.95
SGD_LR = 0.01  # S14's own selected lr, docs/symbolic_stabilization_sgd_calibration_architecture.md
RMSPROP_LR = 0.0003  # S17's own selected lr, docs/symbolic_stabilization_rmsprop_isolation_architecture.md
SEEDS = list(range(40))

CHECKPOINT_FIELDNAMES = ["condition", "n_group", "label", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"]

CONDITIONS = {
    "sgd_momentum0": (SGD_LR, sgd_run_decorrelate_arm, sgd_run_naive_arm),
    "rmsprop_momentum0": (RMSPROP_LR, rmsprop_run_decorrelate_arm, rmsprop_run_naive_arm),
}


def mean(values):
    values = list(values)
    return sum(values) / max(1, len(values))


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


def write_csv(path, rows, fieldnames):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def load_checkpoint():
    done_keys = set()
    rows = []
    if os.path.exists(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                row["seed"] = int(row["seed"])
                for key in ("acquisition_proxy_dependence", "final_proxy_dependence"):
                    row[key] = float(row[key]) if row[key] not in (None, "") else None
                rows.append(row)
                done_keys.add((row["condition"], row["n_group"], row["label"], row["seed"]))
    return done_keys, rows


def append_checkpoint_rows(rows):
    exists = os.path.exists(CHECKPOINT_PATH)
    with open(CHECKPOINT_PATH, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CHECKPOINT_FIELDNAMES)
        if not exists:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    done_keys, rows = load_checkpoint()

    for condition, (lr, run_decorrelate, run_naive) in CONDITIONS.items():
        for seed in SEEDS:
            new_rows = []
            key = (condition, "n1", "decorrelate", seed)
            if key not in done_keys:
                print(f"rmsprop-isolation-repeat {condition} N1 decorrelate seed={seed}", flush=True)
                r = run_decorrelate(lr, [VALIDITY], 0, seed)
                new_rows.append({**r, "condition": condition, "n_group": "n1"})
            key = (condition, "n1", "naive", seed)
            if key not in done_keys:
                print(f"rmsprop-isolation-repeat {condition} N1 naive seed={seed}", flush=True)
                r = run_naive(lr, [VALIDITY], 0, seed)
                new_rows.append({**r, "condition": condition, "n_group": "n1"})
            key = (condition, "n2", "decorrelate", seed)
            if key not in done_keys:
                print(f"rmsprop-isolation-repeat {condition} N2 decorrelate seed={seed}", flush=True)
                r = run_decorrelate(lr, [VALIDITY, VALIDITY], 0, seed)
                new_rows.append({**r, "condition": condition, "n_group": "n2"})
            key = (condition, "n2", "naive", seed)
            if key not in done_keys:
                print(f"rmsprop-isolation-repeat {condition} N2 naive seed={seed}", flush=True)
                r = run_naive(lr, [VALIDITY, VALIDITY], 0, seed)
                new_rows.append({**r, "condition": condition, "n_group": "n2"})
            if new_rows:
                append_checkpoint_rows(new_rows)
                rows.extend(new_rows)
                for row in new_rows:
                    done_keys.add((row["condition"], row["n_group"], row["label"], row["seed"]))

    def final_dep(condition, n_group, label):
        return [abs(r["final_proxy_dependence"]) for r in rows if r["condition"] == condition and r["n_group"] == n_group and r["label"] == label]

    sgd_n1_decorrelate = final_dep("sgd_momentum0", "n1", "decorrelate")
    sgd_n1_naive = final_dep("sgd_momentum0", "n1", "naive")
    sgd_n2_decorrelate = final_dep("sgd_momentum0", "n2", "decorrelate")
    sgd_n2_naive = final_dep("sgd_momentum0", "n2", "naive")

    rmsprop_n1_decorrelate = final_dep("rmsprop_momentum0", "n1", "decorrelate")
    rmsprop_n1_naive = final_dep("rmsprop_momentum0", "n1", "naive")
    rmsprop_n2_decorrelate = final_dep("rmsprop_momentum0", "n2", "decorrelate")
    rmsprop_n2_naive = final_dep("rmsprop_momentum0", "n2", "naive")

    linear_raw_n1_decorrelate = load_linear_raw_n1("decorrelate")
    linear_raw_n2_decorrelate = load_linear_raw_n2("decorrelate")

    # Primary (single test, no correction needed).
    diff_a, diff_b, z_stat, p_value = difference_in_differences(
        sgd_n1_decorrelate, sgd_n2_decorrelate, rmsprop_n1_decorrelate, rmsprop_n2_decorrelate
    )
    primary = {
        "test": "S22_DiD_vs_SGD_momentum0",
        "group_a_mean": round(diff_a, 6),
        "group_b_mean": round(diff_b, 6),
        "stat": round(float(z_stat), 6),
        "p_value": round(float(p_value), 6),
        "significant": bool(p_value < 0.05),
    }

    # Secondary, uncorrected.
    uncorrected = []
    _, _, z2, p2 = difference_in_differences(linear_raw_n1_decorrelate, linear_raw_n2_decorrelate, rmsprop_n1_decorrelate, rmsprop_n2_decorrelate)
    uncorrected.append({"test": "S22_DiD_vs_linear_raw", "group_a_mean": None, "group_b_mean": None, "stat": round(float(z2), 6), "p_value": round(float(p2), 6)})

    for label, decorrelate, naive in [
        ("sgd_momentum0_N1_own_effect", sgd_n1_decorrelate, sgd_n1_naive),
        ("sgd_momentum0_N2_own_effect", sgd_n2_decorrelate, sgd_n2_naive),
        ("rmsprop_momentum0_N1_own_effect", rmsprop_n1_decorrelate, rmsprop_n1_naive),
        ("rmsprop_momentum0_N2_own_effect", rmsprop_n2_decorrelate, rmsprop_n2_naive),
    ]:
        t = compare_groups(decorrelate, naive)
        d = cohens_d(decorrelate, naive)
        uncorrected.append({"test": label, "group_a_mean": round(mean(decorrelate), 6), "group_b_mean": round(mean(naive), 6), "stat": round(float(t["t_stat"]), 6), "p_value": round(float(t["p_value"]), 6), "cohens_d": round(float(d), 6)})

    for label, n2, n1 in [
        ("sgd_momentum0_interference_N2_vs_N1", sgd_n2_decorrelate, sgd_n1_decorrelate),
        ("rmsprop_momentum0_interference_N2_vs_N1", rmsprop_n2_decorrelate, rmsprop_n1_decorrelate),
    ]:
        t = compare_groups(n2, n1)
        d = cohens_d(n2, n1)
        uncorrected.append({"test": label, "group_a_mean": round(mean(n2), 6), "group_b_mean": round(mean(n1), 6), "stat": round(float(t["t_stat"]), 6), "p_value": round(float(t["p_value"]), 6), "cohens_d": round(float(d), 6)})

    write_csv(
        CRITERIA_CSV,
        [primary] + uncorrected,
        ["test", "group_a_mean", "group_b_mean", "stat", "p_value", "cohens_d", "significant"],
    )

    sgd_ratio = mean(sgd_n2_decorrelate) / mean(sgd_n1_decorrelate)
    rmsprop_ratio = mean(rmsprop_n2_decorrelate) / mean(rmsprop_n1_decorrelate)
    linear_raw_ratio = mean(linear_raw_n2_decorrelate) / mean(linear_raw_n1_decorrelate)

    lines = [
        "# Symbolic Stabilization: A Higher-Powered Repeat of the RMSprop Isolation Test (S22)",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/symbolic_stabilization_rmsprop_isolation_repeat.md before any of the data below was collected. Both SGD momentum=0 and RMSprop momentum=0 collected fresh at 40 seeds each (S17's own calibration, not recalibrated); linear_raw reused from its original 15-seed committed summaries for the uncorrected continuity check only.",
        "",
        "## Primary test",
        "",
        "| test | diff (SGD) | diff (RMSprop) | z | p | significant |",
        "|---|---:|---:|---:|---:|---|",
        f"| {primary['test']} | {primary['group_a_mean']:.4f} | {primary['group_b_mean']:.4f} | {primary['stat']:.3f} | {primary['p_value']:.4f} | {primary['significant']} |",
        "",
        "## Secondary (uncorrected)",
        "",
        "| test | group A mean | group B mean | stat | p | Cohen's d |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in uncorrected:
        ga = f"{r['group_a_mean']:.4f}" if r.get("group_a_mean") is not None else "n/a"
        gb = f"{r['group_b_mean']:.4f}" if r.get("group_b_mean") is not None else "n/a"
        d = f"{r['cohens_d']:.3f}" if r.get("cohens_d") is not None else "n/a"
        lines.append(f"| {r['test']} | {ga} | {gb} | {r['stat']:.3f} | {r['p_value']:.4f} | {d} |")

    lines.extend(
        [
            "",
            "## Retention ratios (descriptive, 40 seeds)",
            "",
            "| condition | N1 | N2 | retention ratio |",
            "|---|---:|---:|---:|",
            f"| linear_raw (delta rule, 15 seeds, reused) | {mean(linear_raw_n1_decorrelate):.4f} | {mean(linear_raw_n2_decorrelate):.4f} | {linear_raw_ratio:.4f} |",
            f"| SGD, momentum=0, lr={SGD_LR} (40 seeds, fresh) | {mean(sgd_n1_decorrelate):.4f} | {mean(sgd_n2_decorrelate):.4f} | {sgd_ratio:.4f} |",
            f"| RMSprop, momentum=0, lr={RMSPROP_LR} (40 seeds, fresh) | {mean(rmsprop_n1_decorrelate):.4f} | {mean(rmsprop_n2_decorrelate):.4f} | {rmsprop_ratio:.4f} |",
            "",
            "## Verdict",
            f"Differs from SGD momentum=0 at 40 seeds (S22_DiD_vs_SGD_momentum0): {primary['significant']}.",
        ]
    )
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return primary


if __name__ == "__main__":
    print(run())
