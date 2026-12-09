"""Grid neural_interaction_only: exploration-matched confirmation.

Pre-registered: docs/cue_validity_grid_interaction_exploration_matched.md,
committed before this script was run. Formalizes the diagnostic rerun in
docs/cue_validity_grid_neural_reversal_interaction.md's second addendum
(matching the naive arm's exploration schedule to decorrelate's) into a
proper 15-seed, Holm-corrected, significance-tested comparison. Reuses
make_env/features_for/FEATURE_DIM/holm_bonferroni,
train_episode/read_metrics, and NeuralAgentWrapper unchanged; only the
naive arm's epsilon schedule changes (annealed, matching decorrelate's
acquisition phase, instead of the fixed low intervention epsilon).
"""

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.stats import compare_groups, cohens_d
from experiments.cue_validity_cross_environment_experiment import ACQUISITION_EPISODES, SEEDS, epsilon_schedule, mean
from experiments.cue_validity_grid_reversal_interaction_experiment import (
    FEATURE_DIM,
    VALIDITY_LEVELS,
    holm_bonferroni,
    make_env,
)
from experiments.cue_validity_grid_neural_reversal_interaction_experiment import (
    NUM_BLOCKS,
    read_metrics,
    train_episode,
)
from experiments.cue_validity_nonlinear_experiment import NeuralAgentWrapper

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")
INTERACTION_SUMMARY_CSV = os.path.join(RESULTS_DIR, "cue_validity_grid_neural_interaction_summaries.csv")
CHECKPOINT_CSV = os.path.join(RESULTS_DIR, "cue_validity_grid_interaction_exploration_matched_checkpoint.csv")
CHECKPOINT_FIELDNAMES = ["label", "validity", "seed", "final_proxy_dependence"]


def run_naive_exploration_matched_arm(validity, seed):
    env = make_env(validity, seed)
    env.decorrelate()
    agent = NeuralAgentWrapper(seed + 1_000_000, FEATURE_DIM["interaction_only"])
    for epsilon in epsilon_schedule(ACQUISITION_EPISODES):
        train_episode("interaction_only", agent, env, epsilon)
    _, final_dep = read_metrics("interaction_only", agent, validity)
    return {
        "label": "naive_exploration_matched",
        "validity": validity,
        "seed": seed,
        "final_proxy_dependence": round(final_dep, 6),
    }


def load_decorrelate(validity):
    with open(INTERACTION_SUMMARY_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = []
    for row in rows:
        if row["label"] != "decorrelate":
            continue
        if float(row["validity"]) != validity:
            continue
        out.append(abs(float(row["final_proxy_dependence"])))
    return out


def write_csv(path, rows, fieldnames):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def load_checkpoint():
    if not os.path.exists(CHECKPOINT_CSV):
        return {}
    with open(CHECKPOINT_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {(float(r["validity"]), int(r["seed"])): r for r in rows}


def append_checkpoint(row):
    write_header = not os.path.exists(CHECKPOINT_CSV)
    with open(CHECKPOINT_CSV, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CHECKPOINT_FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    done = load_checkpoint()
    new_rows = []
    for validity in VALIDITY_LEVELS:
        for seed in SEEDS:
            key = (validity, seed)
            if key in done:
                row = done[key]
                row = {"label": row["label"], "validity": float(row["validity"]), "seed": int(row["seed"]), "final_proxy_dependence": float(row["final_proxy_dependence"])}
            else:
                print(f"interaction exploration-matched v{validity} seed={seed}", flush=True)
                row = run_naive_exploration_matched_arm(validity, seed)
                append_checkpoint(row)
            new_rows.append(row)

    write_csv(
        os.path.join(RESULTS_DIR, "cue_validity_grid_interaction_exploration_matched_summaries.csv"),
        new_rows,
        ["label", "validity", "seed", "final_proxy_dependence"],
    )

    results = []
    for validity in VALIDITY_LEVELS:
        decorrelate = load_decorrelate(validity)
        naive = [abs(r["final_proxy_dependence"]) for r in new_rows if r["validity"] == validity]
        test = compare_groups(decorrelate, naive)
        d = cohens_d(decorrelate, naive)
        results.append(
            {
                "validity": validity,
                "decorrelate_mean": round(mean(decorrelate), 6),
                "naive_exploration_matched_mean": round(mean(naive), 6),
                "t_stat": round(float(test["t_stat"]), 6),
                "p_value": round(float(test["p_value"]), 6),
                "cohens_d": round(float(d), 6),
            }
        )

    adjusted = holm_bonferroni([r["p_value"] for r in results])
    for r, adj in zip(results, adjusted):
        r["holm_adjusted_p"] = round(adj, 6)
        r["has_effect"] = bool(adj < 0.05 and r["decorrelate_mean"] > r["naive_exploration_matched_mean"])
        r["reversed_direction_survives"] = bool(adj < 0.05 and r["naive_exploration_matched_mean"] > r["decorrelate_mean"])

    write_csv(
        os.path.join(RESULTS_DIR, "cue_validity_grid_interaction_exploration_matched_criteria.csv"),
        results,
        ["validity", "decorrelate_mean", "naive_exploration_matched_mean", "t_stat", "p_value", "holm_adjusted_p", "cohens_d", "has_effect", "reversed_direction_survives"],
    )

    diagnosis_confirmed = not any(r["reversed_direction_survives"] for r in results if r["validity"] == 0.5)
    lines = [
        "# Grid neural_interaction_only: Exploration-Matched Confirmation",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/cue_validity_grid_interaction_exploration_matched.md before this data was collected. decorrelate is reused unchanged (15 seeds); naive_exploration_matched is new (15 seeds, same seed values, annealed epsilon schedule matching decorrelate's acquisition phase instead of the original fixed low intervention epsilon).",
        "",
        "## Results",
        "",
        "| validity | decorrelate | naive (exploration-matched) | t | raw p | holm p | Cohen's d | has effect | reversed-direction survives |",
        "|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['validity']} | {r['decorrelate_mean']:.4f} | {r['naive_exploration_matched_mean']:.4f} | "
            f"{r['t_stat']:.3f} | {r['p_value']:.4f} | {r['holm_adjusted_p']:.4f} | {r['cohens_d']:.3f} | "
            f"{r['has_effect']} | {r['reversed_direction_survives']} |"
        )
    lines.extend(
        [
            "",
            "## Verdict",
            f"Diagnosis confirmed (reversed-direction result at v=0.5 does not survive with exploration matched): {diagnosis_confirmed}.",
        ]
    )
    with open(os.path.join(REPORTS_DIR, "cue_validity_grid_interaction_exploration_matched_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return results


if __name__ == "__main__":
    run()
