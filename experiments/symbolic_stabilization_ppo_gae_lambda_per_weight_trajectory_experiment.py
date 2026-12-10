"""Per-Weight Trajectory Inspection of PPO's Growth Anomaly, experiment
runner.

Pre-registered design:
docs/symbolic_stabilization_ppo_gae_lambda_per_weight_trajectory.md.
Reuses S26/7.32's environment and PPO configuration
(experiments/symbolic_stabilization_ppo_gae_lambda_interference_experiment.py)
and S23's per-weight-column instrumentation method
(experiments/symbolic_stabilization_per_weight_trajectory_experiment.py),
adapted to ActorCriticNet's first linear layer (net.shared[0]) since PPO's
network has a hidden layer, unlike S23's bare linear agents.
"""

import csv
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".mplconfig"))

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.stats import compare_groups, cohens_d
from experiments.symbolic_stabilization_identity_experiment import make_env
from experiments.symbolic_stabilization_ppo_gae_lambda_interference_experiment import (
    ACQUISITION_BLOCKS,
    BLOCK_SIZE,
    GAE_LAMBDA,
    INTERVENTION_BLOCKS,
    VALIDITY,
    MultiSymbolPPOAgentWrapper,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")
CHECKPOINT_CSV = os.path.join(RESULTS_DIR, "symbolic_stabilization_ppo_gae_lambda_per_weight_trajectory_checkpoint.csv")

TARGET_SYMBOL = 0
FEATURE_INDEX = 1 + TARGET_SYMBOL  # observation_vector(): [phase_norm, cue_bit_0, cue_bit_1, ...]
SEEDS = list(range(30))
CHECKPOINT_BLOCKS = [5, 15, 30]  # matches S23 exactly; INTERVENTION_BLOCKS == 30 here too

CONDITIONS = {
    "n1": 1,
    "n3": 3,
}

CHECKPOINT_FIELDNAMES = ["condition", "seed"] + [f"weight_col_norm_at_block_{b}" for b in CHECKPOINT_BLOCKS] + ["weight_col_norm_at_intervention_start"] + [f"grad_col_mean_norm_block_{b}" for b in CHECKPOINT_BLOCKS]


def run_instrumented_decorrelate_arm(num_symbols, seed_base_val, seed_offset):
    seed = seed_base_val + seed_offset
    cue_validities = [VALIDITY] * num_symbols
    env = make_env(cue_validities, seed)
    agent = MultiSymbolPPOAgentWrapper(seed, env.feature_dim, env.action_count, GAE_LAMBDA)

    for _ in range(ACQUISITION_BLOCKS):
        agent.run_rollout_block(env, BLOCK_SIZE)

    env.decorrelate(symbol_id=TARGET_SYMBOL)

    grad_norms_this_block = []
    grad_col_mean_norm_by_block = {}

    def hook(grad):
        col = grad[:, FEATURE_INDEX].detach()
        grad_norms_this_block.append(float(col.norm().item()))
        return None

    handle = agent.agent.net.shared[0].weight.register_hook(hook)

    weight_col_norm_at_intervention_start = float(
        agent.agent.net.shared[0].weight.detach()[:, FEATURE_INDEX].norm().item()
    )
    weight_col_norm_by_block = {}

    for block in range(1, INTERVENTION_BLOCKS + 1):
        grad_norms_this_block.clear()
        agent.run_rollout_block(env, BLOCK_SIZE)
        if block in CHECKPOINT_BLOCKS:
            weight_col_norm_by_block[block] = float(
                agent.agent.net.shared[0].weight.detach()[:, FEATURE_INDEX].norm().item()
            )
            grad_col_mean_norm_by_block[block] = (
                sum(grad_norms_this_block) / len(grad_norms_this_block) if grad_norms_this_block else 0.0
            )

    handle.remove()

    row = {
        "condition": None,
        "seed": seed_offset,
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
    return {(r["condition"], int(r["seed"])): r for r in rows}


def append_checkpoint(row):
    write_header = not os.path.exists(CHECKPOINT_CSV)
    with open(CHECKPOINT_CSV, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CHECKPOINT_FIELDNAMES)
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
    for cond_index, (cond_name, num_symbols) in enumerate(CONDITIONS.items()):
        seed_base_val = 73_000_000 + cond_index * 10_000
        for seed_offset in SEEDS:
            key = (cond_name, seed_offset)
            if key in done:
                row = done[key]
                row = {k: (float(v) if k not in ("condition", "seed") else v) for k, v in row.items()}
                row["condition"] = cond_name
                row["seed"] = int(row["seed"])
            else:
                print(f"ppo-per-weight-trajectory {cond_name} seed_offset={seed_offset}", flush=True)
                row = run_instrumented_decorrelate_arm(num_symbols, seed_base_val, seed_offset)
                row["condition"] = cond_name
                append_checkpoint(row)
            all_rows.append(row)

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_ppo_gae_lambda_per_weight_trajectory_summaries.csv"),
        all_rows,
        CHECKPOINT_FIELDNAMES,
    )

    def retained_fraction(cond_name, block):
        return [
            r[f"weight_col_norm_at_block_{block}"] / r["weight_col_norm_at_intervention_start"]
            for r in all_rows
            if r["condition"] == cond_name and r["weight_col_norm_at_intervention_start"] > 1e-9
        ]

    def grad_norms(cond_name, block):
        return [r[f"grad_col_mean_norm_block_{block}"] for r in all_rows if r["condition"] == cond_name]

    checkpoint_results = []
    for block in CHECKPOINT_BLOCKS:
        n1_retained = retained_fraction("n1", block)
        n3_retained = retained_fraction("n3", block)
        test = compare_groups(n3_retained, n1_retained)
        d = cohens_d(n3_retained, n1_retained)
        checkpoint_results.append(
            {
                "block": block,
                "n1_retained_mean": round(sum(n1_retained) / len(n1_retained), 6),
                "n3_retained_mean": round(sum(n3_retained) / len(n3_retained), 6),
                "t_stat": round(float(test["t_stat"]), 6),
                "p_value": round(float(test["p_value"]), 6),
                "cohens_d": round(float(d), 6),
            }
        )
    adjusted = holm_bonferroni([r["p_value"] for r in checkpoint_results])
    for r, adj in zip(checkpoint_results, adjusted):
        r["holm_adjusted_p"] = round(adj, 6)
        r["has_effect"] = bool(adj < 0.05 and r["n3_retained_mean"] > r["n1_retained_mean"])

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_ppo_gae_lambda_per_weight_trajectory_criteria.csv"),
        checkpoint_results,
        ["block", "n1_retained_mean", "n3_retained_mean", "t_stat", "p_value", "holm_adjusted_p", "cohens_d", "has_effect"],
    )

    gradient_rows = []
    for block in CHECKPOINT_BLOCKS:
        n1_grad = grad_norms("n1", block)
        n3_grad = grad_norms("n3", block)
        gradient_rows.append(
            {
                "block": block,
                "n1_grad_mean": round(sum(n1_grad) / len(n1_grad), 8),
                "n3_grad_mean": round(sum(n3_grad) / len(n3_grad), 8),
            }
        )
    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_ppo_gae_lambda_per_weight_trajectory_gradients.csv"),
        gradient_rows,
        ["block", "n1_grad_mean", "n3_grad_mean"],
    )

    supported_late = next(r for r in checkpoint_results if r["block"] == 30)["has_effect"]
    n3_exceeds_one = next(r for r in checkpoint_results if r["block"] == 30)["n3_retained_mean"] > 1.0
    n1_exceeds_one = next(r for r in checkpoint_results if r["block"] == 30)["n1_retained_mean"] > 1.0

    lines = [
        "# Per-Weight Trajectory Inspection of PPO's Growth Anomaly",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in "
        "docs/symbolic_stabilization_ppo_gae_lambda_per_weight_trajectory.md before this data was "
        "collected. 30 seeds per condition (N=1, N=3), decorrelate arm only, target_symbol=0, "
        "validity=0.95, gae_lambda=0.0. Checkpoints at blocks 5, 15, 30 (of 30 total intervention "
        "blocks) form one Holm-corrected family for the primary retained-weight-column-norm-fraction "
        "metric, tracked on net.shared[0].weight's column for the target symbol's feature.",
        "",
        "## Primary: retained/grown weight-column norm fraction (||w_col|| relative to intervention start)",
        "",
        "| block | N=1 retained | N=3 retained | t | raw p | holm p | Cohen's d | has effect |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in checkpoint_results:
        lines.append(
            f"| {r['block']} | {r['n1_retained_mean']:.4f} | {r['n3_retained_mean']:.4f} | "
            f"{r['t_stat']:.3f} | {r['p_value']:.4f} | {r['holm_adjusted_p']:.4f} | {r['cohens_d']:.3f} | {r['has_effect']} |"
        )
    lines.extend(
        [
            "",
            "## Secondary, descriptive only: mean per-block gradient-column L2 norm",
            "",
            "| block | N=1 mean |grad| | N=3 mean |grad| |",
            "|---:|---:|---:|",
        ]
    )
    for r in gradient_rows:
        lines.append(f"| {r['block']} | {r['n1_grad_mean']:.6f} | {r['n3_grad_mean']:.6f} |")
    lines.extend(
        [
            "",
            "## Verdict",
            f"N=3 retains/grows significantly more of the decorrelated symbol's own first-layer weight "
            f"column than N=1 by the end of intervention (block 30, Holm-corrected): {supported_late}.",
            f"Descriptive: N=3's retained fraction exceeds 1.0 at block 30 (active growth, not merely "
            f"slower decay): {n3_exceeds_one}. N=1's retained fraction exceeds 1.0 at block 30: {n1_exceeds_one}.",
        ]
    )
    with open(
        os.path.join(REPORTS_DIR, "symbolic_stabilization_ppo_gae_lambda_per_weight_trajectory_report.md"),
        "w",
        encoding="utf-8",
    ) as f:
        f.write("\n".join(lines) + "\n")

    return checkpoint_results


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
