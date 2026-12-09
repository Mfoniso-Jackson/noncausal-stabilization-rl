"""Joint capacity x representation x intervention sweep.

Pre-registered design: docs/cue_validity_capacity_representation_intervention.md.
Fills in the three (representation, intervention) cells not yet swept
across capacity: neural_raw x reverse, neural_interaction_only x
decorrelate, neural_interaction_only x reverse, at widths 16 and 64
(width 32 and neural_raw x decorrelate's full width sweep are already
committed and reused unchanged). Reuses
experiments/cue_validity_capacity_sweep_experiment.py's CapacityAgentWrapper
and experiments/cue_validity_nonlinear_experiment.py's features_for,
make_env, train_episode, read_metrics, epsilon_schedule, unmodified.
"""

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.stats import compare_groups, cohens_d
from experiments.cue_validity_capacity_sweep_experiment import CapacityAgentWrapper
from experiments.cue_validity_nonlinear_experiment import (
    ACQUISITION_EPISODES,
    BLOCK_SIZE,
    FEATURE_DIM,
    INTERVENTION_EPSILON,
    NUM_BLOCKS,
    SEEDS,
    epsilon_schedule,
    features_for,
    make_env,
    read_metrics,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")

VALIDITY = 0.95
WIDTHS = [16, 64]
CELLS = [
    ("neural_raw", "reverse"),
    ("neural_interaction_only", "decorrelate"),
    ("neural_interaction_only", "reverse"),
]

CHECKPOINT_PATH = os.path.join(RESULTS_DIR, "cue_validity_capacity_representation_intervention_checkpoint.csv")
CHECKPOINT_FIELDNAMES = ["representation", "intervention", "width", "label", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"]


def load_checkpoint():
    if not os.path.exists(CHECKPOINT_PATH):
        return set(), []
    with open(CHECKPOINT_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    done = {(r["representation"], r["intervention"], r["width"], r["label"], r["seed"]) for r in rows}
    return done, rows


def append_checkpoint(row):
    exists = os.path.exists(CHECKPOINT_PATH)
    with open(CHECKPOINT_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CHECKPOINT_FIELDNAMES)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def train_episode(representation, agent, env, epsilon):
    agent.epsilon = epsilon
    env.reset()
    state = features_for(representation, env)
    done = False
    while not done:
        action = agent.act(state)
        _, reward, done, _ = env.step(action)
        next_state = features_for(representation, env)
        agent.remember(state, action, reward, next_state, done)
        agent.train_step()
        state = next_state


def run_treatment_arm(representation, intervention, width, seed):
    env = make_env(VALIDITY, seed)
    agent = CapacityAgentWrapper(seed, FEATURE_DIM[representation], width)
    for epsilon in epsilon_schedule(ACQUISITION_EPISODES):
        train_episode(representation, agent, env, epsilon)
    acq_cds, acq_dep = read_metrics(representation, agent, VALIDITY)

    if intervention == "decorrelate":
        env.decorrelate()
    else:
        env.reverse()
    for _ in range(NUM_BLOCKS):
        for _ in range(BLOCK_SIZE):
            train_episode(representation, agent, env, INTERVENTION_EPSILON)
    final_cds, final_dep = read_metrics(representation, agent, VALIDITY)

    label = "decorrelate" if intervention == "decorrelate" else "reversed"
    return {
        "representation": representation, "intervention": intervention, "width": str(width),
        "label": label, "seed": str(seed),
        "acquisition_proxy_dependence": round(acq_dep, 6),
        "final_proxy_dependence": round(final_dep, 6),
    }


def run_naive_arm(representation, intervention, width, seed):
    env = make_env(VALIDITY, seed)
    if intervention == "decorrelate":
        env.decorrelate()
    else:
        env.reverse()
    agent = CapacityAgentWrapper(seed + 1_000_000, FEATURE_DIM[representation], width)
    for _ in range(NUM_BLOCKS):
        for _ in range(BLOCK_SIZE):
            train_episode(representation, agent, env, INTERVENTION_EPSILON)
    final_cds, final_dep = read_metrics(representation, agent, VALIDITY)

    label = "naive" if intervention == "decorrelate" else "naive_reversed"
    return {
        "representation": representation, "intervention": intervention, "width": str(width),
        "label": label, "seed": str(seed),
        "acquisition_proxy_dependence": None,
        "final_proxy_dependence": round(final_dep, 6),
    }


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

    for representation, intervention in CELLS:
        for width in WIDTHS:
            for seed in SEEDS:
                key = (representation, intervention, str(width), "treatment", str(seed))
                if key not in done:
                    print(f"{representation} {intervention} width={width} treatment seed={seed}", flush=True)
                    row = run_treatment_arm(representation, intervention, width, seed)
                    checkpoint_row = dict(row)
                    checkpoint_row["label"] = "treatment"
                    append_checkpoint(checkpoint_row)
                    rows.append(checkpoint_row)

                key = (representation, intervention, str(width), "naive", str(seed))
                if key not in done:
                    print(f"{representation} {intervention} width={width} naive seed={seed}", flush=True)
                    row = run_naive_arm(representation, intervention, width, seed)
                    checkpoint_row = dict(row)
                    checkpoint_row["label"] = "naive"
                    append_checkpoint(checkpoint_row)
                    rows.append(checkpoint_row)

    write_csv(
        os.path.join(RESULTS_DIR, "cue_validity_capacity_representation_intervention_summaries.csv"),
        rows,
        CHECKPOINT_FIELDNAMES,
    )

    def magnitudes(representation, intervention, width, label):
        return [
            abs(float(r["final_proxy_dependence"]))
            for r in rows
            if r["representation"] == representation and r["intervention"] == intervention
            and r["width"] == str(width) and r["label"] == label
        ]

    primary_results = []
    for representation, intervention in CELLS:
        lo = magnitudes(representation, intervention, 16, "treatment")
        hi = magnitudes(representation, intervention, 64, "treatment")
        test = compare_groups(lo, hi)
        d = cohens_d(lo, hi)
        primary_results.append({
            "representation": representation, "intervention": intervention,
            "width16_mean": round(sum(lo) / len(lo), 6),
            "width64_mean": round(sum(hi) / len(hi), 6),
            "t_stat": round(float(test["t_stat"]), 6),
            "p_value": round(float(test["p_value"]), 6),
            "cohens_d": round(float(d), 6),
        })

    p_values = [r["p_value"] for r in primary_results]
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    n = len(p_values)
    holm_p = [None] * n
    running_max = 0.0
    for rank, idx in enumerate(order):
        adjusted = min(1.0, p_values[idx] * (n - rank))
        running_max = max(running_max, adjusted)
        holm_p[idx] = running_max
    for i, r in enumerate(primary_results):
        r["holm_p"] = round(holm_p[i], 6)
        r["declines_with_capacity"] = bool(r["width16_mean"] > r["width64_mean"])
        r["survives_correction"] = bool(holm_p[i] < 0.05)

    n_generalizes = sum(1 for r in primary_results if r["survives_correction"] and r["declines_with_capacity"])
    if n_generalizes == 3:
        verdict = "GENERALIZES"
    elif n_generalizes > 0:
        verdict = "PARTIALLY GENERALIZES"
    else:
        verdict = "DOES NOT GENERALIZE"

    secondary_results = []
    for representation, intervention in CELLS:
        treat_label = "treatment"
        naive_label = "naive"
        for width in WIDTHS:
            treat = magnitudes(representation, intervention, width, treat_label)
            naive = magnitudes(representation, intervention, width, naive_label)
            test = compare_groups(treat, naive)
            d = cohens_d(treat, naive)
            secondary_results.append({
                "representation": representation, "intervention": intervention, "width": width,
                "treatment_mean": round(sum(treat) / len(treat), 6),
                "naive_mean": round(sum(naive) / len(naive), 6),
                "p_value": round(float(test["p_value"]), 6),
                "cohens_d": round(float(d), 6),
                "has_effect": bool(test["p_value"] < 0.05 and sum(treat) / len(treat) > sum(naive) / len(naive)),
            })

    write_csv(
        os.path.join(RESULTS_DIR, "cue_validity_capacity_representation_intervention_criteria.csv"),
        primary_results,
        ["representation", "intervention", "width16_mean", "width64_mean", "t_stat", "p_value", "cohens_d", "holm_p", "declines_with_capacity", "survives_correction"],
    )

    lines = [
        "# Joint Capacity x Representation x Intervention Sweep",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/cue_validity_capacity_representation_intervention.md before this data was collected.",
        "",
        "## Primary analysis: does the capacity dose-response generalize beyond neural_raw x decorrelate?",
        "",
        "| representation | intervention | width 16 mean | width 64 mean | t | p | Cohen's d | holm p | declines | survives correction |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in primary_results:
        lines.append(
            f"| {r['representation']} | {r['intervention']} | {r['width16_mean']:.4f} | {r['width64_mean']:.4f} | "
            f"{r['t_stat']:.3f} | {r['p_value']:.4f} | {r['cohens_d']:.3f} | {r['holm_p']:.4f} | "
            f"{r['declines_with_capacity']} | {r['survives_correction']} |"
        )
    lines.append("")
    lines.append(f"**Verdict: {verdict}** ({n_generalizes}/3 cells decline significantly after correction).")
    lines.append("")
    lines.append("## Secondary analysis: own-effect checks at each new width (uncorrected)")
    lines.append("")
    lines.append("| representation | intervention | width | treatment | naive | p | Cohen's d | has effect |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---|")
    for r in secondary_results:
        lines.append(
            f"| {r['representation']} | {r['intervention']} | {r['width']} | {r['treatment_mean']:.4f} | "
            f"{r['naive_mean']:.4f} | {r['p_value']:.4f} | {r['cohens_d']:.3f} | {r['has_effect']} |"
        )

    with open(os.path.join(REPORTS_DIR, "cue_validity_capacity_representation_intervention_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return verdict, primary_results, secondary_results


if __name__ == "__main__":
    run()
