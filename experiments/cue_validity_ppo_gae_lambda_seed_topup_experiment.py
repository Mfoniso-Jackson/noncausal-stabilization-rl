"""PPO GAE-lambda=0.0 seed top-up: does Section 7.15's lead hold at a
larger sample?

Pre-registered design: docs/cue_validity_ppo_gae_lambda_seed_topup.md,
committed before this new data was collected. Adds 25 new seeds
(offsets 15-39) to the existing 15 (offsets 0-14) from
results/cue_validity_ppo_gae_lambda_sweep_summaries.csv, for
gae_lambda=0.0 at both validity levels only (gae_lambda=1.0's
unambiguous null is not re-examined). Reuses
experiments/cue_validity_ppo_gae_lambda_sweep_experiment.py's
run_decorrelate_arm/run_naive_arm_total_matched/seed_base unchanged.
"""

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.stats import bootstrap_diff_ci, compare_groups, cohens_d
from experiments.cue_validity_proxy_dependence_experiment import mean
from experiments.cue_validity_ppo_gae_lambda_sweep_experiment import (
    run_decorrelate_arm,
    run_naive_arm_total_matched,
    seed_base,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")
ORIGINAL_SUMMARY_CSV = os.path.join(RESULTS_DIR, "cue_validity_ppo_gae_lambda_sweep_summaries.csv")

VALIDITY_LEVELS = [0.5, 0.95]
GAE_LAMBDA = 0.0
LAMBDA_INDEX = 0
TOPUP_SEED_OFFSETS = list(range(15, 40))

CHECKPOINT_PATH = os.path.join(RESULTS_DIR, "cue_validity_ppo_gae_lambda_seed_topup_checkpoint.csv")
CHECKPOINT_FIELDNAMES = ["label", "gae_lambda", "validity", "seed", "final_proxy_dependence", "final_entropy"]


def load_original(label, validity):
    with open(ORIGINAL_SUMMARY_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = []
    for row in rows:
        if row["label"] != label:
            continue
        if float(row["gae_lambda"]) != GAE_LAMBDA:
            continue
        if float(row["validity"]) != validity:
            continue
        out.append(abs(float(row["final_proxy_dependence"])))
    return out


def load_checkpoint():
    done = set()
    rows = []
    if os.path.exists(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                row["gae_lambda"] = float(row["gae_lambda"])
                row["validity"] = float(row["validity"])
                row["seed"] = int(row["seed"])
                row["final_proxy_dependence"] = float(row["final_proxy_dependence"])
                row["final_entropy"] = float(row["final_entropy"])
                rows.append(row)
                done.add((row["label"], row["validity"], row["seed"]))
    return done, rows


def append_checkpoint(row):
    is_new = not os.path.exists(CHECKPOINT_PATH)
    with open(CHECKPOINT_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CHECKPOINT_FIELDNAMES)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def write_csv(path, rows, fieldnames):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def holm_correct(p_values):
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    m = len(p_values)
    holm = [None] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        adjusted = (m - rank) * p_values[idx]
        running_max = max(running_max, adjusted)
        holm[idx] = min(1.0, running_max)
    return holm


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    done, new_rows = load_checkpoint()

    for validity_index, validity in enumerate(VALIDITY_LEVELS):
        for seed_offset in TOPUP_SEED_OFFSETS:
            seed = seed_base(LAMBDA_INDEX, validity_index, seed_offset)
            if ("decorrelate", validity, seed) not in done:
                print(f"topup gae_lambda=0.0 v={validity} decorrelate seed={seed}", flush=True)
                row = run_decorrelate_arm(GAE_LAMBDA, validity, seed)
                append_checkpoint(row)
                new_rows.append(row)
            if ("naive_total_matched", validity, seed) not in done:
                print(f"topup gae_lambda=0.0 v={validity} naive_total_matched seed={seed}", flush=True)
                row = run_naive_arm_total_matched(GAE_LAMBDA, validity, seed)
                append_checkpoint(row)
                new_rows.append(row)

    write_csv(
        os.path.join(RESULTS_DIR, "cue_validity_ppo_gae_lambda_seed_topup_summaries.csv"),
        new_rows,
        CHECKPOINT_FIELDNAMES,
    )

    cells = []
    p_values = []
    for validity in VALIDITY_LEVELS:
        decorrelate = load_original("decorrelate", validity) + [
            abs(r["final_proxy_dependence"]) for r in new_rows if r["label"] == "decorrelate" and r["validity"] == validity
        ]
        naive = load_original("naive_total_matched", validity) + [
            abs(r["final_proxy_dependence"]) for r in new_rows if r["label"] == "naive_total_matched" and r["validity"] == validity
        ]
        test = compare_groups(decorrelate, naive)
        d = cohens_d(decorrelate, naive)
        boot_lo, boot_hi, boot_point = bootstrap_diff_ci(decorrelate, naive, seed=0)
        p_values.append(float(test["p_value"]))
        cells.append(
            {
                "validity": validity,
                "n": len(decorrelate),
                "decorrelate_mean": round(mean(decorrelate), 6),
                "naive_total_matched_mean": round(mean(naive), 6),
                "t_stat": round(float(test["t_stat"]), 6),
                "p_value": round(float(test["p_value"]), 6),
                "cohens_d": round(float(d), 6),
                "bootstrap_diff_lo": round(boot_lo, 6),
                "bootstrap_diff_hi": round(boot_hi, 6),
                "declines_predicted_direction": bool(mean(decorrelate) > mean(naive)),
            }
        )

    holm_p = holm_correct(p_values)
    for cell, hp in zip(cells, holm_p):
        cell["holm_p"] = round(hp, 6)
        cell["significant_corrected"] = bool(hp < 0.05 and cell["declines_predicted_direction"])

    write_csv(
        os.path.join(RESULTS_DIR, "cue_validity_ppo_gae_lambda_seed_topup_criteria.csv"),
        cells,
        [
            "validity",
            "n",
            "decorrelate_mean",
            "naive_total_matched_mean",
            "t_stat",
            "p_value",
            "cohens_d",
            "bootstrap_diff_lo",
            "bootstrap_diff_hi",
            "declines_predicted_direction",
            "holm_p",
            "significant_corrected",
        ],
    )

    num_significant = sum(1 for c in cells if c["significant_corrected"])
    if num_significant == 2:
        verdict = "CONFIRMED"
    elif num_significant == 1:
        verdict = "PARTIALLY CONFIRMED"
    else:
        verdict = "NOT CONFIRMED"

    lines = [
        "# PPO GAE-Lambda=0.0 Seed Top-Up",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/cue_validity_ppo_gae_lambda_seed_topup.md before this new data was collected. Combines the original 15 seeds with 25 new seeds (n=40 total per cell).",
        "",
        "## Primary analysis (2 cells, Holm-corrected as one family)",
        "",
        "| validity | n | decorrelate | naive (total-matched) | t | p | Cohen's d | holm p | predicted direction | significant |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for c in cells:
        lines.append(
            f"| {c['validity']} | {c['n']} | {c['decorrelate_mean']:.4f} | {c['naive_total_matched_mean']:.4f} | "
            f"{c['t_stat']:.3f} | {c['p_value']:.4f} | {c['cohens_d']:.3f} | {c['holm_p']:.4f} | "
            f"{c['declines_predicted_direction']} | {c['significant_corrected']} |"
        )
    lines.extend(
        [
            "",
            f"## Verdict: {verdict}",
        ]
    )
    with open(os.path.join(REPORTS_DIR, "cue_validity_ppo_gae_lambda_seed_topup_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return verdict, cells


if __name__ == "__main__":
    run()
