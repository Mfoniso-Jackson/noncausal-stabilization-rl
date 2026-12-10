"""Locating PPO's Growth Anomaly: Hidden-Layer Amplification vs.
Actor-Head Weighting, experiment runner.

Pre-registered design:
docs/symbolic_stabilization_ppo_gae_lambda_actor_head_trajectory.md.
Reuses S26/7.32-7.33's environment and PPO configuration
(experiments/symbolic_stabilization_ppo_gae_lambda_interference_experiment.py)
and the probe construction from
experiments/symbolic_stabilization_identity_experiment.py's
probe_q_values, replicated here to read the hidden activation
(net.shared(x)) instead of the final logits.
"""

import csv
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".mplconfig"))

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.stats import compare_groups, cohens_d
from env.multi_symbol_cue_validity_env import ACTION_CAUSAL
from experiments.symbolic_stabilization_identity_experiment import TARGET_PHASE, make_env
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
CHECKPOINT_CSV = os.path.join(RESULTS_DIR, "symbolic_stabilization_ppo_gae_lambda_actor_head_trajectory_checkpoint.csv")

TARGET_SYMBOL = 0
SEEDS = list(range(30))
CHECKPOINT_BLOCKS = [5, 15, 30]

CONDITIONS = {
    "n1": 1,
    "n3": 3,
}

CHECKPOINT_FIELDNAMES = (
    ["condition", "seed"]
    + [f"hidden_delta_norm_at_block_{b}" for b in CHECKPOINT_BLOCKS]
    + ["hidden_delta_norm_at_intervention_start"]
    + [f"actor_row_norm_at_block_{b}" for b in CHECKPOINT_BLOCKS]
    + ["actor_row_norm_at_intervention_start"]
)


def hidden_delta_norm(agent, num_symbols, target_symbol):
    """Replicates probe_q_values' exact probe construction, but reads the
    post-ReLU hidden vector (net.shared(x)) instead of the final logits."""
    probe_env = make_env([VALIDITY] * num_symbols, seed=0)
    probe_env.phase = TARGET_PHASE

    def hidden_for(target_present):
        probe_env.cue_present = [0] * probe_env.num_symbols
        probe_env.cue_present[target_symbol] = int(target_present)
        features = probe_env.observation_vector()
        with torch.no_grad():
            x = torch.tensor([features], dtype=torch.float32)
            return agent.agent.net.shared(x).squeeze(0)

    h_present = hidden_for(True)
    h_absent = hidden_for(False)
    return float((h_present - h_absent).norm().item())


def actor_row_norm(agent):
    with torch.no_grad():
        return float(agent.agent.net.actor_head.weight[ACTION_CAUSAL, :].norm().item())


def run_instrumented_decorrelate_arm(num_symbols, seed_base_val, seed_offset):
    seed = seed_base_val + seed_offset
    cue_validities = [VALIDITY] * num_symbols
    env = make_env(cue_validities, seed)
    agent = MultiSymbolPPOAgentWrapper(seed, env.feature_dim, env.action_count, GAE_LAMBDA)

    for _ in range(ACQUISITION_BLOCKS):
        agent.run_rollout_block(env, BLOCK_SIZE)

    env.decorrelate(symbol_id=TARGET_SYMBOL)

    hidden_delta_at_start = hidden_delta_norm(agent, num_symbols, TARGET_SYMBOL)
    actor_row_at_start = actor_row_norm(agent)

    hidden_delta_by_block = {}
    actor_row_by_block = {}

    for block in range(1, INTERVENTION_BLOCKS + 1):
        agent.run_rollout_block(env, BLOCK_SIZE)
        if block in CHECKPOINT_BLOCKS:
            hidden_delta_by_block[block] = hidden_delta_norm(agent, num_symbols, TARGET_SYMBOL)
            actor_row_by_block[block] = actor_row_norm(agent)

    row = {
        "condition": None,
        "seed": seed_offset,
        "hidden_delta_norm_at_intervention_start": round(hidden_delta_at_start, 8),
        "actor_row_norm_at_intervention_start": round(actor_row_at_start, 8),
    }
    for b in CHECKPOINT_BLOCKS:
        row[f"hidden_delta_norm_at_block_{b}"] = round(hidden_delta_by_block[b], 8)
        row[f"actor_row_norm_at_block_{b}"] = round(actor_row_by_block[b], 8)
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
        seed_base_val = 74_000_000 + cond_index * 10_000
        for seed_offset in SEEDS:
            key = (cond_name, seed_offset)
            if key in done:
                row = done[key]
                row = {k: (float(v) if k not in ("condition", "seed") else v) for k, v in row.items()}
                row["condition"] = cond_name
                row["seed"] = int(row["seed"])
            else:
                print(f"ppo-actor-head-trajectory {cond_name} seed_offset={seed_offset}", flush=True)
                row = run_instrumented_decorrelate_arm(num_symbols, seed_base_val, seed_offset)
                row["condition"] = cond_name
                append_checkpoint(row)
            all_rows.append(row)

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_ppo_gae_lambda_actor_head_trajectory_summaries.csv"),
        all_rows,
        CHECKPOINT_FIELDNAMES,
    )

    def retained_fraction(cond_name, block, metric_prefix, start_key):
        return [
            r[f"{metric_prefix}_at_block_{block}"] / r[start_key]
            for r in all_rows
            if r["condition"] == cond_name and r[start_key] > 1e-9
        ]

    def build_family(metric_prefix, start_key, label):
        checkpoint_results = []
        for block in CHECKPOINT_BLOCKS:
            n1_retained = retained_fraction("n1", block, metric_prefix, start_key)
            n3_retained = retained_fraction("n3", block, metric_prefix, start_key)
            test = compare_groups(n3_retained, n1_retained)
            d = cohens_d(n3_retained, n1_retained)
            checkpoint_results.append(
                {
                    "family": label,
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
        return checkpoint_results

    hidden_family = build_family("hidden_delta_norm", "hidden_delta_norm_at_intervention_start", "hidden_delta")
    actor_family = build_family("actor_row_norm", "actor_row_norm_at_intervention_start", "actor_head_row")

    all_results = hidden_family + actor_family
    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_ppo_gae_lambda_actor_head_trajectory_criteria.csv"),
        all_results,
        ["family", "block", "n1_retained_mean", "n3_retained_mean", "t_stat", "p_value", "holm_adjusted_p", "cohens_d", "has_effect"],
    )

    hidden_effect_30 = next(r for r in hidden_family if r["block"] == 30)["has_effect"]
    actor_effect_30 = next(r for r in actor_family if r["block"] == 30)["has_effect"]

    if hidden_effect_30 and not actor_effect_30:
        reading = (
            "Hidden-delta family significant, actor-head family not -- the growth is a nonlinear "
            "amplification effect in the hidden layer's ReLU gating, not a change in actor-head weighting"
        )
    elif actor_effect_30 and not hidden_effect_30:
        reading = (
            "Actor-head family significant, hidden-delta family not -- the hidden representation's "
            "sensitivity to the target cue is comparable across N, but the actor head itself learns to "
            "weight that signal more strongly as N grows"
        )
    elif hidden_effect_30 and actor_effect_30:
        reading = "Both families significant -- the growth is distributed across both the hidden layer and the actor head"
    else:
        reading = (
            "Neither family significant -- the growth does not localize to either probed locus; "
            "remaining candidates are the critic head or the training dynamics (advantage "
            "normalization/clipping), not directly instrumented here"
        )

    lines = [
        "# Locating PPO's Growth Anomaly: Hidden-Layer Amplification vs. Actor-Head Weighting",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in "
        "docs/symbolic_stabilization_ppo_gae_lambda_actor_head_trajectory.md before this data was "
        "collected. 30 seeds per condition (N=1, N=3), decorrelate arm only, target_symbol=0, "
        "validity=0.95, gae_lambda=0.0. Two independent families, each Holm-corrected across its own "
        "3 checkpoints (blocks 5, 15, 30).",
        "",
        "## Hidden-delta family: retained/grown hidden-activation-delta norm fraction",
        "",
        "| block | N=1 retained | N=3 retained | t | raw p | holm p | Cohen's d | has effect |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in hidden_family:
        lines.append(
            f"| {r['block']} | {r['n1_retained_mean']:.4f} | {r['n3_retained_mean']:.4f} | "
            f"{r['t_stat']:.3f} | {r['p_value']:.4f} | {r['holm_adjusted_p']:.4f} | {r['cohens_d']:.3f} | {r['has_effect']} |"
        )
    lines.extend(
        [
            "",
            "## Actor-head family: retained/grown causal-row norm fraction",
            "",
            "| block | N=1 retained | N=3 retained | t | raw p | holm p | Cohen's d | has effect |",
            "|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for r in actor_family:
        lines.append(
            f"| {r['block']} | {r['n1_retained_mean']:.4f} | {r['n3_retained_mean']:.4f} | "
            f"{r['t_stat']:.3f} | {r['p_value']:.4f} | {r['holm_adjusted_p']:.4f} | {r['cohens_d']:.3f} | {r['has_effect']} |"
        )
    lines.extend(["", "## Reading", "", reading])
    with open(
        os.path.join(REPORTS_DIR, "symbolic_stabilization_ppo_gae_lambda_actor_head_trajectory_report.md"),
        "w",
        encoding="utf-8",
    ) as f:
        f.write("\n".join(lines) + "\n")

    return all_results, reading


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
