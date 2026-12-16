"""Reduced-Precision Replay Buffer Storage: Validation Against P2
(item 15), experiment runner.

Pre-registered design:
docs/symbolic_stabilization_population_vectorized_replay_dtype_scaleup.md,
written and committed before any data below was collected.

Reuses
experiments/population_multisymbol_endogenous_validity_vectorized_validation_experiment.py's
own run_interacting unmodified, overriding only its
AGENT_REPLAY_DTYPE/AGENT_REPLAY_ACTION_DTYPE module constants (torch.float16,
torch.int8) and the seed range.
"""

import csv
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

import experiments.population_multisymbol_endogenous_validity_vectorized_validation_experiment as base

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")

NUM_RUNS = 15

CHECKPOINT = os.path.join(
    RESULTS_DIR, "population_multisymbol_endogenous_validity_vectorized_replay_dtype_validation_checkpoint.csv"
)
TRAJ_CHECKPOINT = os.path.join(
    RESULTS_DIR, "population_multisymbol_endogenous_validity_vectorized_replay_dtype_validation_trajectories.csv"
)
FIELDNAMES = ["run_index", "seed_base", "acquisition_mean_proxy_dependence", "final_validity"]
TRAJ_FIELDNAMES = ["run_index", "validity_trajectory_json"]

P2_PUBLISHED_MEAN = 0.162097
P2_PUBLISHED_SD = 0.003138


def run_interacting_with_reduced_precision(seed_base):
    base.AGENT_REPLAY_DTYPE = torch.float16
    base.AGENT_REPLAY_ACTION_DTYPE = torch.int8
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


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    ckpt = load_checkpoint()

    print("Running float16/int8-storage interacting arm (multi-symbol)...")
    for i in range(NUM_RUNS):
        if i in ckpt:
            continue
        seed_base = 98_000_000 + i * 100
        trajectory, acq_dep = run_interacting_with_reduced_precision(seed_base)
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

    rel_error_vs_p2 = abs(new_mean - P2_PUBLISHED_MEAN) / P2_PUBLISHED_MEAN
    validated = rel_error_vs_p2 <= 0.10

    summary_rows = [
        {
            "implementation": "batched_torch_float16_int8_storage",
            "population_size": base.POPULATION_SIZE,
            "num_symbols": 2,
            "num_runs": NUM_RUNS,
            "mean_final_validity": round(new_mean, 6),
            "sd_final_validity": round(new_sd, 6),
            "p2_published_mean": P2_PUBLISHED_MEAN,
            "p2_published_sd": P2_PUBLISHED_SD,
            "relative_error_vs_p2": round(rel_error_vs_p2, 6),
            "validated": validated,
        }
    ]
    write_csv(
        os.path.join(
            RESULTS_DIR, "population_multisymbol_endogenous_validity_vectorized_replay_dtype_validation_summaries.csv"
        ),
        summary_rows,
        list(summary_rows[0].keys()),
    )

    verdict_text = "VALIDATED" if validated else "NOT VALIDATED -- do not trust float16/int8 storage until this is investigated"

    lines = [
        "# Reduced-Precision Replay Buffer Storage: Validation Against P2 (item 15)",
        "",
        "## Pre-registration",
        "Design and the 10% relative-error tolerance were written and committed in"
        " docs/symbolic_stabilization_population_vectorized_replay_dtype_scaleup.md before any data below was collected.",
        "",
        "## Result",
        f"New mean final-acquisition-round validity (target symbol, float16/int8 storage): {new_mean:.6f} "
        f"(SD={new_sd:.6f}, n={NUM_RUNS}).",
        f"P2's own mean (N=20, 2 symbols, float32/long storage, sequential): {P2_PUBLISHED_MEAN}.",
        f"Relative error vs. P2 mean: {rel_error_vs_p2 * 100:.4f}%.",
        "",
        f"**Verdict: {verdict_text}**",
    ]

    with open(
        os.path.join(
            REPORTS_DIR, "population_multisymbol_endogenous_validity_vectorized_replay_dtype_validation_report.md"
        ),
        "w",
        encoding="utf-8",
    ) as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    return validated, new_mean, new_sd, final_validities


if __name__ == "__main__":
    run()
