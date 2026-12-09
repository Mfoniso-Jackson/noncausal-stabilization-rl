"""PPO capacity sweep seed top-up: widths 16 and 64, seeds 15-29.

Pre-registered: docs/cue_validity_ppo_capacity_sweep_topup.md, committed
before this script was run. Adds 15 new seeds to both arms at both new
widths, combines with the existing 15 (0-14) from
results/cue_validity_ppo_capacity_sweep_summaries.csv for n=30 per cell,
and recomputes the full 6-cell Holm-Bonferroni family (reused width-32
cells are already at n=30 and unchanged). Checkpointed per
(width, validity, label, seed) so an interrupted run can resume.
"""

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.stats import bootstrap_diff_ci, compare_groups, cohens_d
from experiments.cue_validity_proxy_dependence_experiment import mean
from experiments.cue_validity_ppo_capacity_sweep_experiment import (
    NEW_WIDTHS,
    REUSED_WIDTH,
    VALIDITY_LEVELS,
    load_reused_width32,
    run_decorrelate_arm,
    run_naive_arm_total_matched,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")
ORIGINAL_SWEEP_CSV = os.path.join(RESULTS_DIR, "cue_validity_ppo_capacity_sweep_summaries.csv")
CHECKPOINT_CSV = os.path.join(RESULTS_DIR, "cue_validity_ppo_capacity_sweep_topup_checkpoint.csv")

TOPUP_SEEDS = list(range(15, 30))
FIELDNAMES = ["label", "width", "validity", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"]


def load_original(width, validity, label):
    with open(ORIGINAL_SWEEP_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = []
    for row in rows:
        if row["label"] != label:
            continue
        if int(row["width"]) != width or float(row["validity"]) != validity:
            continue
        out.append(abs(float(row["final_proxy_dependence"])))
    return out


def load_checkpoint():
    if not os.path.exists(CHECKPOINT_CSV):
        return {}
    with open(CHECKPOINT_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    done = {}
    for row in rows:
        key = (row["label"], int(row["width"]), float(row["validity"]), int(row["seed"]))
        done[key] = row
    return done


def append_checkpoint(row):
    write_header = not os.path.exists(CHECKPOINT_CSV)
    with open(CHECKPOINT_CSV, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        out = {k: row.get(k, "") for k in FIELDNAMES}
        writer.writerow(out)


def write_csv(path, rows, fieldnames):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    done = load_checkpoint()
    new_rows = []
    for width in NEW_WIDTHS:
        for validity in VALIDITY_LEVELS:
            for seed in TOPUP_SEEDS:
                key_d = ("decorrelate", width, validity, seed)
                if key_d in done:
                    row = done[key_d]
                else:
                    print(f"capacity topup width={width} v{validity} decorrelate seed={seed}", flush=True)
                    row = run_decorrelate_arm(width, validity, seed)
                    append_checkpoint(row)
                new_rows.append({"label": "decorrelate", "width": width, "validity": validity, "seed": seed, "final_proxy_dependence": float(row["final_proxy_dependence"])})

                key_n = ("naive_total_matched", width, validity, seed)
                if key_n in done:
                    row = done[key_n]
                else:
                    print(f"capacity topup width={width} v{validity} naive_total_matched seed={seed}", flush=True)
                    row = run_naive_arm_total_matched(width, validity, seed)
                    append_checkpoint(row)
                new_rows.append({"label": "naive_total_matched", "width": width, "validity": validity, "seed": seed, "final_proxy_dependence": float(row["final_proxy_dependence"])})

    write_csv(
        os.path.join(RESULTS_DIR, "cue_validity_ppo_capacity_sweep_topup_summaries.csv"),
        new_rows,
        ["label", "width", "validity", "seed", "final_proxy_dependence"],
    )

    results = []
    for width in NEW_WIDTHS:
        for validity in VALIDITY_LEVELS:
            decorrelate = load_original(width, validity, "decorrelate") + [
                abs(r["final_proxy_dependence"]) for r in new_rows if r["width"] == width and r["validity"] == validity and r["label"] == "decorrelate"
            ]
            naive = load_original(width, validity, "naive_total_matched") + [
                abs(r["final_proxy_dependence"]) for r in new_rows if r["width"] == width and r["validity"] == validity and r["label"] == "naive_total_matched"
            ]
            test = compare_groups(decorrelate, naive)
            d = cohens_d(decorrelate, naive)
            boot_lo, boot_hi, _ = bootstrap_diff_ci(decorrelate, naive, seed=0)
            results.append(
                {
                    "width": width,
                    "validity": validity,
                    "n": len(decorrelate),
                    "decorrelate_mean": round(mean(decorrelate), 6),
                    "naive_mean": round(mean(naive), 6),
                    "t_stat": round(float(test["t_stat"]), 6),
                    "p_value": round(float(test["p_value"]), 6),
                    "cohens_d": round(float(d), 6),
                    "bootstrap_diff_lo": round(boot_lo, 6),
                    "bootstrap_diff_hi": round(boot_hi, 6),
                }
            )
    for validity in VALIDITY_LEVELS:
        decorrelate, naive = load_reused_width32(validity)
        test = compare_groups(decorrelate, naive)
        d = cohens_d(decorrelate, naive)
        boot_lo, boot_hi, _ = bootstrap_diff_ci(decorrelate, naive, seed=0)
        results.append(
            {
                "width": REUSED_WIDTH,
                "validity": validity,
                "n": len(decorrelate),
                "decorrelate_mean": round(mean(decorrelate), 6),
                "naive_mean": round(mean(naive), 6),
                "t_stat": round(float(test["t_stat"]), 6),
                "p_value": round(float(test["p_value"]), 6),
                "cohens_d": round(float(d), 6),
                "bootstrap_diff_lo": round(boot_lo, 6),
                "bootstrap_diff_hi": round(boot_hi, 6),
            }
        )

    results.sort(key=lambda r: (r["width"], r["validity"]))
    from experiments.cue_validity_ppo_capacity_sweep_experiment import holm_bonferroni

    adjusted = holm_bonferroni([r["p_value"] for r in results])
    for r, adj in zip(results, adjusted):
        r["holm_adjusted_p"] = round(adj, 6)
        r["has_effect"] = bool(adj < 0.05 and r["decorrelate_mean"] > r["naive_mean"])

    write_csv(
        os.path.join(RESULTS_DIR, "cue_validity_ppo_capacity_sweep_topup_criteria.csv"),
        results,
        ["width", "validity", "n", "decorrelate_mean", "naive_mean", "t_stat", "p_value", "holm_adjusted_p", "cohens_d", "bootstrap_diff_lo", "bootstrap_diff_hi", "has_effect"],
    )

    any_effect = any(r["has_effect"] for r in results)
    lines = [
        "# PPO Capacity Sweep Seed Top-Up (n=30)",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/cue_validity_ppo_capacity_sweep_topup.md before this data was collected. 15 new seeds (15-29) added to both new widths (16, 64), combined with the original 15 (0-14) for n=30 per cell. Width 32's cells reuse the main comparison's already-collected n=30 data unchanged.",
        "",
        "## Capacity curve (total-episode-matched comparison, n=30)",
        "",
        "| width | validity | n | decorrelate | naive | t | raw p | holm p | Cohen's d | bootstrap diff CI | has effect |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['width']} | {r['validity']} | {r['n']} | {r['decorrelate_mean']:.3f} | {r['naive_mean']:.3f} | "
            f"{r['t_stat']:.3f} | {r['p_value']:.4f} | {r['holm_adjusted_p']:.4f} | {r['cohens_d']:.3f} | "
            f"[{r['bootstrap_diff_lo']:.3f}, {r['bootstrap_diff_hi']:.3f}] | {r['has_effect']} |"
        )
    lines.extend(
        [
            "",
            "## Verdict",
            f"Any width shows a significant effect after correction at n=30: {any_effect}.",
        ]
    )
    with open(os.path.join(REPORTS_DIR, "cue_validity_ppo_capacity_sweep_topup_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return results


if __name__ == "__main__":
    run()
