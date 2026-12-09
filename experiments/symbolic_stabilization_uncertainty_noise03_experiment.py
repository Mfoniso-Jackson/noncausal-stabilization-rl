"""New noise level (0.3) for the proportional-interference-under-
uncertainty line, testing S25's uncertainty-mechanism extension.

Pre-registered design: docs/symbolic_stabilization_mechanistic_model_extension.md.
Reuses run_decorrelate_arm/run_naive_arm from
experiments/symbolic_stabilization_proportional_interference_uncertainty_experiment.py
unchanged (both already generic over num_symbols and reward_noise) --
only a new reward_noise value (0.3, the midpoint between the two
already-tested levels) is run, at N=1 and N=2, 40 seeds each, matching
S20's own power.
"""

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.symbolic_stabilization_proportional_interference_uncertainty_experiment import (
    SEEDS,
    run_decorrelate_arm,
    run_naive_arm,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")
CHECKPOINT_PATH = os.path.join(RESULTS_DIR, "symbolic_stabilization_uncertainty_noise03_checkpoint.csv")
CHECKPOINT_FIELDNAMES = ["label", "num_symbols", "reward_noise", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"]

REWARD_NOISE = 0.3
N_VALUES = [1, 2]


def load_checkpoint():
    if not os.path.exists(CHECKPOINT_PATH):
        return {}, []
    with open(CHECKPOINT_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    done = {(r["label"], int(r["num_symbols"]), int(r["seed"])) for r in rows}
    return done, rows


def append_checkpoint(row):
    write_header = not os.path.exists(CHECKPOINT_PATH)
    with open(CHECKPOINT_PATH, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CHECKPOINT_FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def write_csv(path, rows, fieldnames):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    done, rows = load_checkpoint()
    for num_symbols in N_VALUES:
        for seed in SEEDS:
            key_d = ("decorrelate_0", num_symbols, seed)
            if key_d not in done:
                print(f"noise03 N{num_symbols} decorrelate seed={seed}", flush=True)
                row = run_decorrelate_arm(num_symbols, REWARD_NOISE, seed)
                append_checkpoint(row)
                rows.append(row)
            key_n = ("naive_0", num_symbols, seed)
            if key_n not in done:
                print(f"noise03 N{num_symbols} naive seed={seed}", flush=True)
                row = run_naive_arm(num_symbols, REWARD_NOISE, seed)
                append_checkpoint(row)
                rows.append(row)

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_uncertainty_noise03_summaries.csv"),
        rows,
        CHECKPOINT_FIELDNAMES,
    )

    def final_dep(num_symbols, label):
        return [abs(float(r["final_proxy_dependence"])) for r in rows if int(r["num_symbols"]) == num_symbols and r["label"] == label]

    n1_decorrelate = final_dep(1, "decorrelate_0")
    n2_decorrelate = final_dep(2, "decorrelate_0")
    n1_mean = sum(n1_decorrelate) / len(n1_decorrelate)
    n2_mean = sum(n2_decorrelate) / len(n2_decorrelate)
    ratio = n2_mean / n1_mean

    lines = [
        "# Uncertainty Axis: New Noise=0.3 Point (for S25's extended-model held-out test)",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/symbolic_stabilization_mechanistic_model_extension.md before this data was collected. Reuses run_decorrelate_arm/run_naive_arm from the proportional-interference-under-uncertainty experiment unchanged; only reward_noise=0.3 is new, at 40 seeds, N=1 and N=2.",
        "",
        "## Retention ratio at noise=0.3",
        "",
        f"N=1 mean |proxy_dependence|: {n1_mean:.6f}",
        f"N=2 mean |proxy_dependence|: {n2_mean:.6f}",
        f"Retention ratio: {ratio:.6f} ({ratio*100:.2f}%)",
        "",
        "## For comparison (already established, S20, 40 seeds)",
        "",
        "| noise | N1 | N2 | retention ratio |",
        "|---:|---:|---:|---:|",
        "| 0.0 | 0.1104 | 0.0498 | 45.11% |",
        f"| 0.3 | {n1_mean:.4f} | {n2_mean:.4f} | {ratio*100:.2f}% |",
        "| 0.6 | 0.0393 | 0.0195 | 49.75% |",
    ]
    with open(os.path.join(REPORTS_DIR, "symbolic_stabilization_uncertainty_noise03_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return n1_mean, n2_mean, ratio


if __name__ == "__main__":
    run()
