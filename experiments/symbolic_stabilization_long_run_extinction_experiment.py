"""Symbolic Stabilization: Does Persistence Ever Fully Extinguish? experiment runner.

Pre-registered design: docs/symbolic_stabilization_long_run_extinction.md.
Reuses env/cue_validity_env.py::CueValidityEnv,
experiments/cue_validity_proxy_dependence_experiment.py::LinearAgentWrapper,
epsilon_schedule, probe_q_values/read_metrics, and
metrics/cue_validity.py::extinction_half_life unchanged. The only change
is a 10x longer post-intervention budget (15,000 vs. 1,500 episodes),
with proxy_dependence recorded at every block rather than only the final
one.
"""

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.stats import compare_groups, cohens_d
from experiments.cue_validity_proxy_dependence_experiment import (
    LinearAgentWrapper,
    epsilon_schedule,
    make_env,
    mean,
    read_metrics,
    train_episode,
)
from metrics.cue_validity import extinction_half_life

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")

VALIDITY = 0.95
SEEDS = list(range(15))
ACQUISITION_EPISODES = 3000
EXTENDED_INTERVENTION_EPISODES = 15000
BLOCK_SIZE = 50
NUM_BLOCKS = EXTENDED_INTERVENTION_EPISODES // BLOCK_SIZE
INTERVENTION_EPSILON = 0.04


def run_decorrelate_arm(seed):
    env = make_env(VALIDITY, seed)
    agent = LinearAgentWrapper(seed, orthogonal=False)
    for epsilon in epsilon_schedule(ACQUISITION_EPISODES):
        train_episode("linear_raw", agent, env, epsilon)
    acq_cds, acq_dep = read_metrics("linear_raw", agent, VALIDITY)

    env.decorrelate()
    block_cds_values = []
    final_dep = None
    for block_index in range(NUM_BLOCKS):
        for _ in range(BLOCK_SIZE):
            train_episode("linear_raw", agent, env, INTERVENTION_EPSILON)
        block_cds, block_dep = read_metrics("linear_raw", agent, VALIDITY)
        block_cds_values.append(block_cds)
        final_dep = block_dep

    half_life = extinction_half_life(block_cds_values, acq_cds)
    return {
        "acquisition_cds": round(acq_cds, 6),
        "acquisition_proxy_dependence": round(acq_dep, 6),
        "final_proxy_dependence": round(final_dep, 6),
        "extinction_half_life_blocks": half_life,
        "censored": bool(half_life >= NUM_BLOCKS),
    }, block_cds_values


def run_naive_arm(seed):
    env = make_env(VALIDITY, seed)
    env.decorrelate()
    agent = LinearAgentWrapper(seed + 1_000_000, orthogonal=False)
    final_dep = None
    for block_index in range(NUM_BLOCKS):
        for _ in range(BLOCK_SIZE):
            train_episode("linear_raw", agent, env, INTERVENTION_EPSILON)
        _, final_dep = read_metrics("linear_raw", agent, VALIDITY)
    return {"final_proxy_dependence": round(final_dep, 6)}


def write_csv(path, rows, fieldnames):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    decorrelate_summaries = []
    naive_summaries = []
    block_rows = []

    for seed in SEEDS:
        print(f"long-run-extinction decorrelate seed={seed}", flush=True)
        summary, block_cds_values = run_decorrelate_arm(seed)
        summary["seed"] = seed
        decorrelate_summaries.append(summary)
        for block_index, cds in enumerate(block_cds_values):
            block_rows.append({"seed": seed, "block_index": block_index, "cds": round(cds, 6)})

        print(f"long-run-extinction naive seed={seed}", flush=True)
        naive_summary = run_naive_arm(seed)
        naive_summary["seed"] = seed
        naive_summaries.append(naive_summary)

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_long_run_extinction_decorrelate_summaries.csv"),
        decorrelate_summaries,
        ["seed", "acquisition_cds", "acquisition_proxy_dependence", "final_proxy_dependence", "extinction_half_life_blocks", "censored"],
    )
    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_long_run_extinction_naive_summaries.csv"),
        naive_summaries,
        ["seed", "final_proxy_dependence"],
    )
    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_long_run_extinction_blocks.csv"),
        block_rows,
        ["seed", "block_index", "cds"],
    )

    decorrelate_final = [abs(r["final_proxy_dependence"]) for r in decorrelate_summaries]
    naive_final = [abs(r["final_proxy_dependence"]) for r in naive_summaries]
    test = compare_groups(decorrelate_final, naive_final)
    d = cohens_d(decorrelate_final, naive_final)
    fully_resolved = bool(test["p_value"] >= 0.05)

    censored_count = sum(1 for r in decorrelate_summaries if r["censored"])

    lines = [
        "# Symbolic Stabilization: Does Persistence Ever Fully Extinguish?",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/symbolic_stabilization_long_run_extinction.md before any of the data below was collected. Post-intervention budget extended to 15,000 episodes (10x the standard 1,500), both arms.",
        "",
        "## Results",
        "",
        f"Decorrelate arm final |proxy_dependence| (mean over 15 seeds, at episode 15,000 post-intervention): {mean(decorrelate_final):.4f}",
        f"Naive arm final |proxy_dependence| (same budget): {mean(naive_final):.4f}",
        f"t={float(test['t_stat']):.3f}, p={float(test['p_value']):.4f}, Cohen's d={float(d):.3f}",
        "",
        f"Extinction half-life still censored (never reached half of acquisition-end CDS within 300 blocks / 15,000 episodes) for {censored_count}/15 seeds.",
        "",
        "## Verdict",
        f"Persistence fully resolves by episode 15,000 post-intervention (decorrelate indistinguishable from naive): {fully_resolved}.",
    ]
    with open(os.path.join(REPORTS_DIR, "symbolic_stabilization_long_run_extinction_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return {"decorrelate_mean": mean(decorrelate_final), "naive_mean": mean(naive_final), "fully_resolved": fully_resolved}


if __name__ == "__main__":
    print(run())
