"""Per-Weight Update Trajectory Inspection (S23) experiment runner.

Pre-registered design: docs/symbolic_stabilization_per_weight_trajectory.md.
Reuses LinearSGDAgentWrapper
(experiments/symbolic_stabilization_sgd_calibration_architecture_experiment.py)
and LinearRMSpropAgentWrapper
(experiments/symbolic_stabilization_rmsprop_isolation_architecture_experiment.py),
and make_env/train_episode/epsilon_schedule/ACQUISITION_EPISODES/NUM_BLOCKS/
BLOCK_SIZE/INTERVENTION_EPSILON
(experiments/symbolic_stabilization_neural_architecture_experiment.py), all
unchanged. Instrumentation is added purely externally -- a gradient hook on
the decorrelated symbol's input-weight column, and read-only snapshots of
that column at block boundaries -- so neither wrapper's training dynamics
are touched.
"""

import csv
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".mplconfig"))

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.stats import compare_groups, cohens_d
from experiments.symbolic_stabilization_neural_architecture_experiment import (
    ACQUISITION_EPISODES,
    BLOCK_SIZE,
    INTERVENTION_EPSILON,
    NUM_BLOCKS,
    epsilon_schedule,
    make_env,
    train_episode,
)
from experiments.symbolic_stabilization_sgd_calibration_architecture_experiment import LinearSGDAgentWrapper
from experiments.symbolic_stabilization_rmsprop_isolation_architecture_experiment import LinearRMSpropAgentWrapper

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")
CHECKPOINT_CSV = os.path.join(RESULTS_DIR, "symbolic_stabilization_per_weight_trajectory_checkpoint.csv")

CUE_VALIDITIES = [0.95, 0.95]
TARGET_SYMBOL = 0
FEATURE_INDEX = 1 + TARGET_SYMBOL  # observation_vector(): [phase_norm, cue_bit_0, cue_bit_1, ...]
SGD_LR = 0.01
RMSPROP_LR = 0.0003
SEEDS = list(range(30))
CHECKPOINT_BLOCKS = [5, 15, 30]

OPTIMIZERS = {
    "sgd_momentum0": (LinearSGDAgentWrapper, SGD_LR),
    "rmsprop_momentum0": (LinearRMSpropAgentWrapper, RMSPROP_LR),
}

CHECKPOINT_FIELDNAMES = ["optimizer", "seed", "block"] + [f"weight_col_norm_at_block_{b}" for b in CHECKPOINT_BLOCKS] + ["weight_col_norm_at_intervention_start"] + [f"grad_col_mean_norm_block_{b}" for b in CHECKPOINT_BLOCKS]


def run_instrumented_decorrelate_arm(agent_cls, lr, seed):
    env = make_env(CUE_VALIDITIES, seed)
    agent = agent_cls(seed, env.feature_dim, env.action_count, lr)

    for epsilon in epsilon_schedule(ACQUISITION_EPISODES):
        train_episode(agent, env, epsilon)

    env.decorrelate(symbol_id=TARGET_SYMBOL)

    grad_norms_this_block = []
    grad_col_mean_norm_by_block = {}

    def hook(grad):
        col = grad[:, FEATURE_INDEX].detach()
        grad_norms_this_block.append(float(col.norm().item()))
        return None

    handle = agent.online.linear.weight.register_hook(hook)

    weight_col_norm_at_intervention_start = float(
        agent.online.linear.weight.detach()[:, FEATURE_INDEX].norm().item()
    )
    weight_col_norm_by_block = {}

    for block in range(1, NUM_BLOCKS + 1):
        grad_norms_this_block.clear()
        for _ in range(BLOCK_SIZE):
            train_episode(agent, env, INTERVENTION_EPSILON)
        if block in CHECKPOINT_BLOCKS:
            weight_col_norm_by_block[block] = float(
                agent.online.linear.weight.detach()[:, FEATURE_INDEX].norm().item()
            )
            grad_col_mean_norm_by_block[block] = (
                sum(grad_norms_this_block) / len(grad_norms_this_block) if grad_norms_this_block else 0.0
            )

    handle.remove()

    row = {
        "optimizer": None,
        "seed": seed,
        "weight_col_norm_at_intervention_start": round(weight_col_norm_at_intervention_start, 8),
    }
    for b in CHECKPOINT_BLOCKS:
        row[f"weight_col_norm_at_block_{b}"] = round(weight_col_norm_by_block[b], 8)
        row[f"grad_col_mean_norm_block_{b}"] = round(grad_col_mean_norm_by_block[b], 8)
    return row


def load_checkpoint():
    if not os.path.exists(CHECKPOINT_CSV):
        return {}
    with open(CHECKPOINT_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {(r["optimizer"], int(r["seed"])): r for r in rows}


def append_checkpoint(row):
    write_header = not os.path.exists(CHECKPOINT_CSV)
    with open(CHECKPOINT_CSV, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[fn for fn in CHECKPOINT_FIELDNAMES if fn != "block"])
        if write_header:
            writer.writeheader()
        writer.writerow({k: row[k] for k in writer.fieldnames})


def write_csv(path, rows, fieldnames):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def holm_bonferroni(pvals):
    n = len(pvals)
    indexed = sorted(range(n), key=lambda i: pvals[i])
    adjusted = [None] * n
    running_max = 0.0
    for rank, i in enumerate(indexed):
        m = n - rank
        adj = pvals[i] * m
        running_max = max(running_max, adj)
        adjusted[i] = min(1.0, running_max)
    return [adjusted[i] for i in range(n)]


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    done = load_checkpoint()
    all_rows = []
    for opt_name, (agent_cls, lr) in OPTIMIZERS.items():
        for seed in SEEDS:
            key = (opt_name, seed)
            if key in done:
                row = done[key]
                row = {k: (float(v) if k != "optimizer" else v) for k, v in row.items() if k != "seed"}
                row["optimizer"] = opt_name
                row["seed"] = seed
            else:
                print(f"per-weight-trajectory {opt_name} seed={seed}", flush=True)
                row = run_instrumented_decorrelate_arm(agent_cls, lr, seed)
                row["optimizer"] = opt_name
                append_checkpoint(row)
            all_rows.append(row)

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_per_weight_trajectory_summaries.csv"),
        all_rows,
        [fn for fn in CHECKPOINT_FIELDNAMES if fn != "block"],
    )

    def retained_fraction(opt_name, block):
        return [
            r[f"weight_col_norm_at_block_{block}"] / r["weight_col_norm_at_intervention_start"]
            for r in all_rows
            if r["optimizer"] == opt_name and r["weight_col_norm_at_intervention_start"] > 1e-9
        ]

    def grad_norms(opt_name, block):
        return [r[f"grad_col_mean_norm_block_{block}"] for r in all_rows if r["optimizer"] == opt_name]

    checkpoint_results = []
    for block in CHECKPOINT_BLOCKS:
        sgd_retained = retained_fraction("sgd_momentum0", block)
        rms_retained = retained_fraction("rmsprop_momentum0", block)
        test = compare_groups(rms_retained, sgd_retained)
        d = cohens_d(rms_retained, sgd_retained)
        checkpoint_results.append(
            {
                "block": block,
                "sgd_retained_mean": round(sum(sgd_retained) / len(sgd_retained), 6),
                "rmsprop_retained_mean": round(sum(rms_retained) / len(rms_retained), 6),
                "t_stat": round(float(test["t_stat"]), 6),
                "p_value": round(float(test["p_value"]), 6),
                "cohens_d": round(float(d), 6),
            }
        )
    adjusted = holm_bonferroni([r["p_value"] for r in checkpoint_results])
    for r, adj in zip(checkpoint_results, adjusted):
        r["holm_adjusted_p"] = round(adj, 6)
        r["has_effect"] = bool(adj < 0.05 and r["sgd_retained_mean"] > r["rmsprop_retained_mean"])

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_per_weight_trajectory_criteria.csv"),
        checkpoint_results,
        ["block", "sgd_retained_mean", "rmsprop_retained_mean", "t_stat", "p_value", "holm_adjusted_p", "cohens_d", "has_effect"],
    )

    gradient_rows = []
    for block in CHECKPOINT_BLOCKS:
        sgd_grad = grad_norms("sgd_momentum0", block)
        rms_grad = grad_norms("rmsprop_momentum0", block)
        gradient_rows.append(
            {
                "block": block,
                "sgd_grad_mean": round(sum(sgd_grad) / len(sgd_grad), 8),
                "rmsprop_grad_mean": round(sum(rms_grad) / len(rms_grad), 8),
            }
        )
    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_per_weight_trajectory_gradients.csv"),
        gradient_rows,
        ["block", "sgd_grad_mean", "rmsprop_grad_mean"],
    )

    supported_late = next(r for r in checkpoint_results if r["block"] == 30)["has_effect"]
    lines = [
        "# Per-Weight Update Trajectory Inspection (S23)",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/symbolic_stabilization_per_weight_trajectory.md before this data was collected. 30 seeds per optimizer, N=2 decorrelate arm only, target_symbol=0, validity=0.95. Checkpoints at blocks 5, 15, 30 (of 30 total intervention blocks) form one Holm-corrected family for the primary retained-weight-norm-fraction metric.",
        "",
        "## Primary: retained weight-column norm fraction (||w_col|| relative to intervention start)",
        "",
        "| block | SGD retained | RMSprop retained | t | raw p | holm p | Cohen's d | has effect |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in checkpoint_results:
        lines.append(
            f"| {r['block']} | {r['sgd_retained_mean']:.4f} | {r['rmsprop_retained_mean']:.4f} | "
            f"{r['t_stat']:.3f} | {r['p_value']:.4f} | {r['holm_adjusted_p']:.4f} | {r['cohens_d']:.3f} | {r['has_effect']} |"
        )
    lines.extend(
        [
            "",
            "## Secondary, descriptive only: mean per-block gradient-column L2 norm",
            "",
            "| block | SGD mean |grad| | RMSprop mean |grad| |",
            "|---:|---:|---:|",
        ]
    )
    for r in gradient_rows:
        lines.append(f"| {r['block']} | {r['sgd_grad_mean']:.6f} | {r['rmsprop_grad_mean']:.6f} |")
    lines.extend(
        [
            "",
            "## Verdict",
            f"SGD retains significantly more of the decorrelated symbol's input weight than RMSprop by the end of intervention (block 30, Holm-corrected), matching S22's N=2 own-effect direction: {supported_late}.",
        ]
    )
    with open(os.path.join(REPORTS_DIR, "symbolic_stabilization_per_weight_trajectory_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return checkpoint_results


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
