"""The Narrower Advantage-Std Ablation, Repeated at Higher Power.
Experiment runner.

Pre-registered design:
docs/symbolic_stabilization_ppo_advantage_std_ablation_v2_repeat.md.
Reuses Section 7.40's harness
(experiments/symbolic_stabilization_ppo_advantage_std_ablation_v2_experiment.py)
unchanged -- same FIXED_ADV_STD, same run_decorrelate_arm/
run_naive_arm_total_matched -- doubling to 60 seeds per condition on a
fully disjoint seed base, following the precedent set by every prior
higher-powered repeat in this project (S20, S22, Section 7.39).
"""

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.stats import bootstrap_diff_ci, compare_groups, cohens_d, holm_bonferroni
from experiments.symbolic_stabilization_ppo_advantage_std_ablation_v2_experiment import (
    FIXED_ADV_STD,
    run_decorrelate_arm,
    run_naive_arm_total_matched,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")

SEEDS = list(range(60))
SEED_BASE_N1 = 86_000_000
SEED_BASE_N3 = 87_000_000

CHECKPOINT_PATH = os.path.join(RESULTS_DIR, "symbolic_stabilization_ppo_advantage_std_ablation_v2_repeat_checkpoint.csv")
CHECKPOINT_FIELDNAMES = ["label", "num_symbols", "seed", "final_proxy_dependence"]


def mean(values):
    values = list(values)
    return sum(values) / max(1, len(values))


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
        r["seed"] = int(r["seed"])
        r["final_proxy_dependence"] = float(r["final_proxy_dependence"])
    return rows


def append_checkpoint(row):
    is_new = not os.path.exists(CHECKPOINT_PATH)
    with open(CHECKPOINT_PATH, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CHECKPOINT_FIELDNAMES)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def values_for(rows, num_symbols, label):
    return [abs(r["final_proxy_dependence"]) for r in rows if r["num_symbols"] == num_symbols and r["label"] == label]


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    done = load_checkpoint()
    done_keys = {(r["label"], r["num_symbols"], r["seed"]) for r in done}
    summaries = list(done)

    for num_symbols, seed_base in [(1, SEED_BASE_N1), (3, SEED_BASE_N3)]:
        for seed_offset in SEEDS:
            seed = seed_base + seed_offset
            key_d = ("decorrelate_0", num_symbols, seed)
            if key_d not in done_keys:
                print(f"adv-std-ablation-v2-repeat N={num_symbols} decorrelate seed={seed}", flush=True)
                row = run_decorrelate_arm(num_symbols, seed)
                append_checkpoint(row)
                summaries.append(row)
            key_n = ("naive_0", num_symbols, seed)
            if key_n not in done_keys:
                print(f"adv-std-ablation-v2-repeat N={num_symbols} naive seed={seed}", flush=True)
                row = run_naive_arm_total_matched(num_symbols, seed)
                append_checkpoint(row)
                summaries.append(row)

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_ppo_advantage_std_ablation_v2_repeat_summaries.csv"),
        summaries,
        CHECKPOINT_FIELDNAMES,
    )

    n1_decorrelate = values_for(summaries, 1, "decorrelate_0")
    n1_naive = values_for(summaries, 1, "naive_0")
    n3_decorrelate = values_for(summaries, 3, "decorrelate_0")
    n3_naive = values_for(summaries, 3, "naive_0")

    results = []

    def add_result(name, group_a, group_b):
        test = compare_groups(group_a, group_b)
        d = cohens_d(group_a, group_b)
        boot_lo, boot_hi, _ = bootstrap_diff_ci(group_a, group_b, seed=0)
        results.append(
            {
                "test": name,
                "group_a_mean": round(mean(group_a), 6),
                "group_b_mean": round(mean(group_b), 6),
                "stat": round(float(test["t_stat"]), 6),
                "p_value": round(float(test["p_value"]), 6),
                "cohens_d": round(float(d), 6),
                "bootstrap_diff_lo": round(boot_lo, 6),
                "bootstrap_diff_hi": round(boot_hi, 6),
            }
        )

    add_result("ablation_N1_own_effect", n1_decorrelate, n1_naive)
    add_result("ablation_N3_own_effect", n3_decorrelate, n3_naive)
    add_result("ablation_interference_N3_vs_N1", n3_decorrelate, n1_decorrelate)

    primary_pvals = [r["p_value"] for r in results]
    adjusted = holm_bonferroni(primary_pvals)
    for r, adj in zip(results, adjusted):
        r["holm_adjusted_p"] = round(adj, 6)
        r["significant"] = bool(adj < 0.05)

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_ppo_advantage_std_ablation_v2_repeat_criteria.csv"),
        results,
        ["test", "group_a_mean", "group_b_mean", "stat", "p_value", "holm_adjusted_p", "cohens_d", "bootstrap_diff_lo", "bootstrap_diff_hi", "significant"],
    )

    def result_for(name):
        return next(r for r in results if r["test"] == name)

    n1_own = result_for("ablation_N1_own_effect")
    n3_own = result_for("ablation_N3_own_effect")
    interference = result_for("ablation_interference_N3_vs_N1")

    n1_own_ok = n1_own["significant"] and n1_own["group_a_mean"] > n1_own["group_b_mean"]
    n3_own_ok = n3_own["significant"] and n3_own["group_a_mean"] > n3_own["group_b_mean"]
    still_growing = interference["significant"] and interference["group_a_mean"] > interference["group_b_mean"]

    if n1_own_ok and n3_own_ok:
        if still_growing:
            reading = (
                "Both manipulation checks pass but the growth anomaly survives with the intervention-phase "
                "divisor pinned equal -- the advantage-std channel is not sufficient on its own; something "
                "else drives the anomaly. Reported as a genuine falsification of the causal reading."
            )
        else:
            reading = (
                "Both manipulation checks pass and the growth anomaly is not significant (or reverses) once "
                "the intervention-phase divisor is pinned equal across conditions -- the advantage-std "
                "channel is causally necessary: Section 7.35's mechanism is confirmed causally."
            )
    elif n1_own_ok and not n3_own_ok:
        shrinking = n3_own["cohens_d"] < 0.481
        if shrinking:
            reading = (
                "N3's own-effect size shrank relative to Section 7.40's 0.481 (the shrinking-with-more-seeds "
                "signature of a structural confound, as in Section 7.39) -- this specific design is retired "
                "rather than attempted again."
            )
        else:
            reading = (
                "N3's own-effect still fails to reach significance, but the effect size held steady or grew "
                "relative to Section 7.40's 0.481 -- a genuine, still-underpowered effect. Reported as "
                "inconclusive; the question needs a different approach (e.g. a paired/within-seed design), "
                "not more seeds."
            )
    else:
        reading = (
            "A manipulation check failed in a way not anticipated by the pre-registered reading rule; "
            "requires its own diagnosis before any claim is made about the causal question."
        )

    lines = [
        "# The Narrower Advantage-Std Ablation, Repeated at Higher Power",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in "
        "docs/symbolic_stabilization_ppo_advantage_std_ablation_v2_repeat.md before any of the data below "
        "was collected. 60 fresh seeds per condition, fully disjoint from Section 7.40; same "
        f"intervention-phase-only fixed divisor ({FIXED_ADV_STD}), unchanged.",
        "",
        "## Results",
        "",
        "| test | group A mean | group B mean | stat | raw p | holm/adj p | Cohen's d | bootstrap diff CI | significant |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['test']} | {r['group_a_mean']:.4f} | {r['group_b_mean']:.4f} | {r['stat']:.3f} | "
            f"{r['p_value']:.4f} | {r['holm_adjusted_p']:.4f} | {r['cohens_d']:.3f} | "
            f"[{r['bootstrap_diff_lo']:.4f}, {r['bootstrap_diff_hi']:.4f}] | {r['significant']} |"
        )
    lines.extend(["", "## Reading", "", reading])
    with open(
        os.path.join(REPORTS_DIR, "symbolic_stabilization_ppo_advantage_std_ablation_v2_repeat_report.md"),
        "w",
        encoding="utf-8",
    ) as f:
        f.write("\n".join(lines) + "\n")

    return results, reading


if __name__ == "__main__":
    run()
