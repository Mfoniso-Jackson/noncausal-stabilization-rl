"""PPO entropy-coefficient sweep: can raising the entropy bonus alone
produce a detectable single-symbol persistence baseline?

Pre-registered design: docs/cue_validity_ppo_entropy_coefficient_sweep.md,
committed before this data was collected. Reuses the existing,
already-validated total-episode-matched single-symbol design unchanged
(experiments/cue_validity_ppo_experiment.py's run_rollout_block/
read_metrics/probe_logits, experiments/cue_validity_proxy_dependence_experiment.py's
make_env) except for PPOAgent's entropy_coef, which this experiment
varies.
"""

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.ppo_agent import PPOAgent
from analysis.stats import bootstrap_diff_ci, compare_groups, cohens_d
from experiments.cue_validity_proxy_dependence_experiment import make_env, mean
from experiments.cue_validity_ppo_experiment import probe_logits, read_metrics, run_rollout_block
from metrics.cue_validity import policy_entropy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")

VALIDITY_LEVELS = [0.5, 0.95]
ENTROPY_LEVELS = [0.05, 0.1]
NUM_SEEDS = 15
BLOCK_SIZE = 50
ACQUISITION_EPISODES = 800
INTERVENTION_EPISODES = 1500
TOTAL_EPISODES = ACQUISITION_EPISODES + INTERVENTION_EPISODES
ACQUISITION_BLOCKS = ACQUISITION_EPISODES // BLOCK_SIZE
INTERVENTION_BLOCKS = INTERVENTION_EPISODES // BLOCK_SIZE
TOTAL_BLOCKS = TOTAL_EPISODES // BLOCK_SIZE

CHECKPOINT_PATH = os.path.join(RESULTS_DIR, "cue_validity_ppo_entropy_coefficient_sweep_checkpoint.csv")
CHECKPOINT_FIELDNAMES = [
    "label",
    "entropy_coef",
    "validity",
    "seed",
    "final_proxy_dependence",
    "final_entropy",
]


def seed_base(entropy_index, validity_index, seed):
    return 30_000_000 + entropy_index * 10_000 + validity_index * 1_000 + seed


def run_decorrelate_arm(entropy_coef, validity, seed):
    env = make_env(validity, seed)
    agent = PPOAgent(feature_dim=6, seed=seed, entropy_coef=entropy_coef)

    for _ in range(ACQUISITION_BLOCKS):
        run_rollout_block(agent, env, BLOCK_SIZE)

    env.decorrelate()
    for _ in range(INTERVENTION_BLOCKS):
        run_rollout_block(agent, env, BLOCK_SIZE)
    _, final_dep = read_metrics(agent, validity)
    q1_final = probe_logits(agent, validity, True)
    final_entropy = policy_entropy(q1_final, (0, 1, 2, 3))

    return {
        "label": "decorrelate",
        "entropy_coef": entropy_coef,
        "validity": validity,
        "seed": seed,
        "final_proxy_dependence": round(final_dep, 6),
        "final_entropy": round(final_entropy, 6),
    }


def run_naive_arm_total_matched(entropy_coef, validity, seed):
    env = make_env(validity, seed)
    env.decorrelate()
    agent = PPOAgent(feature_dim=6, seed=seed + 1_000_000, entropy_coef=entropy_coef)
    for _ in range(TOTAL_BLOCKS):
        run_rollout_block(agent, env, BLOCK_SIZE)
    _, final_dep = read_metrics(agent, validity)
    q1_final = probe_logits(agent, validity, True)
    final_entropy = policy_entropy(q1_final, (0, 1, 2, 3))
    return {
        "label": "naive_total_matched",
        "entropy_coef": entropy_coef,
        "validity": validity,
        "seed": seed,
        "final_proxy_dependence": round(final_dep, 6),
        "final_entropy": round(final_entropy, 6),
    }


def load_checkpoint():
    done = set()
    rows = []
    if os.path.exists(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                row["entropy_coef"] = float(row["entropy_coef"])
                row["validity"] = float(row["validity"])
                row["seed"] = int(row["seed"])
                row["final_proxy_dependence"] = float(row["final_proxy_dependence"])
                row["final_entropy"] = float(row["final_entropy"])
                rows.append(row)
                done.add((row["label"], row["entropy_coef"], row["validity"], row["seed"]))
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
    done, rows = load_checkpoint()

    for entropy_index, entropy_coef in enumerate(ENTROPY_LEVELS):
        for validity_index, validity in enumerate(VALIDITY_LEVELS):
            for seed_offset in range(NUM_SEEDS):
                seed = seed_base(entropy_index, validity_index, seed_offset)
                if ("decorrelate", entropy_coef, validity, seed) not in done:
                    print(f"entropy={entropy_coef} v={validity} decorrelate seed={seed}", flush=True)
                    row = run_decorrelate_arm(entropy_coef, validity, seed)
                    append_checkpoint(row)
                    rows.append(row)
                if ("naive_total_matched", entropy_coef, validity, seed) not in done:
                    print(f"entropy={entropy_coef} v={validity} naive_total_matched seed={seed}", flush=True)
                    row = run_naive_arm_total_matched(entropy_coef, validity, seed)
                    append_checkpoint(row)
                    rows.append(row)

    write_csv(
        os.path.join(RESULTS_DIR, "cue_validity_ppo_entropy_coefficient_sweep_summaries.csv"),
        rows,
        CHECKPOINT_FIELDNAMES,
    )

    cells = []
    p_values = []
    for entropy_coef in ENTROPY_LEVELS:
        for validity in VALIDITY_LEVELS:
            decorrelate = [
                abs(r["final_proxy_dependence"])
                for r in rows
                if r["label"] == "decorrelate" and r["entropy_coef"] == entropy_coef and r["validity"] == validity
            ]
            naive = [
                abs(r["final_proxy_dependence"])
                for r in rows
                if r["label"] == "naive_total_matched" and r["entropy_coef"] == entropy_coef and r["validity"] == validity
            ]
            decorrelate_entropy = mean(
                r["final_entropy"]
                for r in rows
                if r["label"] == "decorrelate" and r["entropy_coef"] == entropy_coef and r["validity"] == validity
            )
            naive_entropy = mean(
                r["final_entropy"]
                for r in rows
                if r["label"] == "naive_total_matched" and r["entropy_coef"] == entropy_coef and r["validity"] == validity
            )
            test = compare_groups(decorrelate, naive)
            d = cohens_d(decorrelate, naive)
            boot_lo, boot_hi, boot_point = bootstrap_diff_ci(decorrelate, naive, seed=0)
            p_values.append(float(test["p_value"]))
            cells.append(
                {
                    "entropy_coef": entropy_coef,
                    "validity": validity,
                    "decorrelate_mean": round(mean(decorrelate), 6),
                    "naive_total_matched_mean": round(mean(naive), 6),
                    "decorrelate_final_entropy": round(decorrelate_entropy, 6),
                    "naive_final_entropy": round(naive_entropy, 6),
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
        os.path.join(RESULTS_DIR, "cue_validity_ppo_entropy_coefficient_sweep_criteria.csv"),
        cells,
        [
            "entropy_coef",
            "validity",
            "decorrelate_mean",
            "naive_total_matched_mean",
            "decorrelate_final_entropy",
            "naive_final_entropy",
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

    any_working = any(c["significant_corrected"] for c in cells)
    verdict = "WORKING CONFIGURATION FOUND" if any_working else "NO CELL SURVIVES CORRECTION"

    lines = [
        "# PPO Entropy-Coefficient Sweep",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/cue_validity_ppo_entropy_coefficient_sweep.md before this data was collected.",
        "",
        "## Primary analysis (4 cells, Holm-corrected as one family)",
        "",
        "| entropy_coef | validity | decorrelate | naive (total-matched) | t | p | Cohen's d | holm p | predicted direction | significant |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for c in cells:
        lines.append(
            f"| {c['entropy_coef']} | {c['validity']} | {c['decorrelate_mean']:.4f} | {c['naive_total_matched_mean']:.4f} | "
            f"{c['t_stat']:.3f} | {c['p_value']:.4f} | {c['cohens_d']:.3f} | {c['holm_p']:.4f} | "
            f"{c['declines_predicted_direction']} | {c['significant_corrected']} |"
        )
    lines.extend(
        [
            "",
            "## Diagnostic: final policy entropy (did raising entropy_coef prevent collapse?)",
            "",
            "| entropy_coef | validity | decorrelate final entropy | naive final entropy |",
            "|---:|---:|---:|---:|",
        ]
    )
    for c in cells:
        lines.append(f"| {c['entropy_coef']} | {c['validity']} | {c['decorrelate_final_entropy']:.4f} | {c['naive_final_entropy']:.4f} |")
    lines.extend(
        [
            "",
            f"## Verdict: {verdict}",
            "",
            f"At least one cell significant after Holm correction, in the predicted direction: {any_working}.",
        ]
    )
    with open(os.path.join(REPORTS_DIR, "cue_validity_ppo_entropy_coefficient_sweep_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return verdict, cells


if __name__ == "__main__":
    run()
