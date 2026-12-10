"""Locating PPO's Growth Anomaly: Critic Head and Advantage-Normalization
Dynamics, experiment runner.

Pre-registered design:
docs/symbolic_stabilization_ppo_gae_lambda_critic_and_advantage_trajectory.md.
Reuses S26/7.32-7.34's environment and PPO configuration
(experiments/symbolic_stabilization_ppo_gae_lambda_interference_experiment.py)
and the probe construction from Section 7.34's hidden_delta_norm, now
reading net.critic_head instead. Advantage-batch statistics are read via
PPOAgent._compute_gae, called read-only immediately before the normal
update() call that uses the same computation internally.
"""

import csv
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".mplconfig"))

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.stats import compare_groups, cohens_d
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
CHECKPOINT_CSV = os.path.join(RESULTS_DIR, "symbolic_stabilization_ppo_gae_lambda_critic_and_advantage_trajectory_checkpoint.csv")

TARGET_SYMBOL = 0
SEEDS = list(range(30))
CHECKPOINT_BLOCKS = [5, 15, 30]

CONDITIONS = {
    "n1": 1,
    "n3": 3,
}

CHECKPOINT_FIELDNAMES = (
    ["condition", "seed"]
    + [f"critic_delta_at_block_{b}" for b in CHECKPOINT_BLOCKS]
    + ["critic_delta_at_intervention_start"]
    + [f"adv_std_block_{b}" for b in CHECKPOINT_BLOCKS]
    + [f"adv_mean_block_{b}" for b in CHECKPOINT_BLOCKS]
)


def critic_value_delta(agent, num_symbols, target_symbol):
    """Same present/absent probe construction as Section 7.34's
    hidden_delta_norm, reading net.critic_head instead."""
    probe_env = make_env([VALIDITY] * num_symbols, seed=0)
    probe_env.phase = TARGET_PHASE

    def value_for(target_present):
        probe_env.cue_present = [0] * probe_env.num_symbols
        probe_env.cue_present[target_symbol] = int(target_present)
        features = probe_env.observation_vector()
        with torch.no_grad():
            x = torch.tensor([features], dtype=torch.float32)
            hidden = agent.agent.net.shared(x)
            value = agent.agent.net.critic_head(hidden).squeeze(-1)
            return float(value.item())

    v_present = value_for(True)
    v_absent = value_for(False)
    return abs(v_present - v_absent)


def run_rollout_block_instrumented(agent, env, num_episodes):
    """Mirrors MultiSymbolPPOAgentWrapper.run_rollout_block exactly, but
    reads the raw (pre-normalization) advantage batch via _compute_gae
    before calling update() -- _compute_gae has no side effects, so
    update() recomputing the same values internally is safe."""
    for _ in range(num_episodes):
        env.reset()
        state = env.observation_vector()
        done = False
        while not done:
            action = agent.agent.act(state)
            _, reward, done, _ = env.step(action)
            agent.agent.record_outcome(reward, done)
            state = env.observation_vector()

    advantages, _ = agent.agent._compute_gae(last_value=0.0)
    n = len(advantages)
    adv_mean = sum(advantages) / n if n else 0.0
    adv_var = sum((a - adv_mean) ** 2 for a in advantages) / n if n else 0.0
    adv_std = adv_var**0.5

    agent.agent.update(last_value=0.0)
    return adv_mean, adv_std


def run_instrumented_decorrelate_arm(num_symbols, seed_base_val, seed_offset):
    seed = seed_base_val + seed_offset
    cue_validities = [VALIDITY] * num_symbols
    env = make_env(cue_validities, seed)
    agent = MultiSymbolPPOAgentWrapper(seed, env.feature_dim, env.action_count, GAE_LAMBDA)

    for _ in range(ACQUISITION_BLOCKS):
        agent.run_rollout_block(env, BLOCK_SIZE)

    env.decorrelate(symbol_id=TARGET_SYMBOL)

    critic_delta_at_start = critic_value_delta(agent, num_symbols, TARGET_SYMBOL)

    critic_delta_by_block = {}
    adv_std_by_block = {}
    adv_mean_by_block = {}

    for block in range(1, INTERVENTION_BLOCKS + 1):
        adv_mean, adv_std = run_rollout_block_instrumented(agent, env, BLOCK_SIZE)
        if block in CHECKPOINT_BLOCKS:
            critic_delta_by_block[block] = critic_value_delta(agent, num_symbols, TARGET_SYMBOL)
            adv_std_by_block[block] = adv_std
            adv_mean_by_block[block] = adv_mean

    row = {
        "condition": None,
        "seed": seed_offset,
        "critic_delta_at_intervention_start": round(critic_delta_at_start, 8),
    }
    for b in CHECKPOINT_BLOCKS:
        row[f"critic_delta_at_block_{b}"] = round(critic_delta_by_block[b], 8)
        row[f"adv_std_block_{b}"] = round(adv_std_by_block[b], 8)
        row[f"adv_mean_block_{b}"] = round(adv_mean_by_block[b], 8)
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
        seed_base_val = 75_000_000 + cond_index * 10_000
        for seed_offset in SEEDS:
            key = (cond_name, seed_offset)
            if key in done:
                row = done[key]
                row = {k: (float(v) if k not in ("condition", "seed") else v) for k, v in row.items()}
                row["condition"] = cond_name
                row["seed"] = int(row["seed"])
            else:
                print(f"ppo-critic-advantage-trajectory {cond_name} seed_offset={seed_offset}", flush=True)
                row = run_instrumented_decorrelate_arm(num_symbols, seed_base_val, seed_offset)
                row["condition"] = cond_name
                append_checkpoint(row)
            all_rows.append(row)

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_ppo_gae_lambda_critic_and_advantage_trajectory_summaries.csv"),
        all_rows,
        CHECKPOINT_FIELDNAMES,
    )

    def critic_retained_fraction(cond_name, block):
        return [
            r[f"critic_delta_at_block_{block}"] / r["critic_delta_at_intervention_start"]
            for r in all_rows
            if r["condition"] == cond_name and r["critic_delta_at_intervention_start"] > 1e-9
        ]

    def adv_std_values(cond_name, block):
        return [r[f"adv_std_block_{block}"] for r in all_rows if r["condition"] == cond_name]

    def adv_mean_values(cond_name, block):
        return [r[f"adv_mean_block_{block}"] for r in all_rows if r["condition"] == cond_name]

    critic_family = []
    for block in CHECKPOINT_BLOCKS:
        n1_retained = critic_retained_fraction("n1", block)
        n3_retained = critic_retained_fraction("n3", block)
        test = compare_groups(n3_retained, n1_retained)
        d = cohens_d(n3_retained, n1_retained)
        critic_family.append(
            {
                "family": "critic_probe",
                "block": block,
                "n1_value": round(sum(n1_retained) / len(n1_retained), 6),
                "n3_value": round(sum(n3_retained) / len(n3_retained), 6),
                "t_stat": round(float(test["t_stat"]), 6),
                "p_value": round(float(test["p_value"]), 6),
                "cohens_d": round(float(d), 6),
            }
        )
    adjusted = holm_bonferroni([r["p_value"] for r in critic_family])
    for r, adj in zip(critic_family, adjusted):
        r["holm_adjusted_p"] = round(adj, 6)
        r["has_effect"] = bool(adj < 0.05 and r["n3_value"] > r["n1_value"])

    adv_family = []
    for block in CHECKPOINT_BLOCKS:
        n1_std = adv_std_values("n1", block)
        n3_std = adv_std_values("n3", block)
        test = compare_groups(n3_std, n1_std)
        d = cohens_d(n3_std, n1_std)
        adv_family.append(
            {
                "family": "advantage_std",
                "block": block,
                "n1_value": round(sum(n1_std) / len(n1_std), 6),
                "n3_value": round(sum(n3_std) / len(n3_std), 6),
                "t_stat": round(float(test["t_stat"]), 6),
                "p_value": round(float(test["p_value"]), 6),
                "cohens_d": round(float(d), 6),
            }
        )
    adjusted = holm_bonferroni([r["p_value"] for r in adv_family])
    for r, adj in zip(adv_family, adjusted):
        r["holm_adjusted_p"] = round(adj, 6)
        r["has_effect"] = bool(adj < 0.05)  # two-sided: any significant difference counts

    all_results = critic_family + adv_family
    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_ppo_gae_lambda_critic_and_advantage_trajectory_criteria.csv"),
        all_results,
        ["family", "block", "n1_value", "n3_value", "t_stat", "p_value", "holm_adjusted_p", "cohens_d", "has_effect"],
    )

    adv_mean_rows = []
    for block in CHECKPOINT_BLOCKS:
        n1_mean = adv_mean_values("n1", block)
        n3_mean = adv_mean_values("n3", block)
        adv_mean_rows.append(
            {
                "block": block,
                "n1_adv_mean": round(sum(n1_mean) / len(n1_mean), 6),
                "n3_adv_mean": round(sum(n3_mean) / len(n3_mean), 6),
            }
        )
    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_ppo_gae_lambda_critic_and_advantage_trajectory_adv_means.csv"),
        adv_mean_rows,
        ["block", "n1_adv_mean", "n3_adv_mean"],
    )

    critic_effect_30 = next(r for r in critic_family if r["block"] == 30)["has_effect"]
    adv_effect_30 = next(r for r in adv_family if r["block"] == 30)["has_effect"]
    adv_30 = next(r for r in adv_family if r["block"] == 30)
    adv_n3_smaller = adv_30["n3_value"] < adv_30["n1_value"]

    if critic_effect_30 and adv_effect_30 and adv_n3_smaller:
        reading = (
            "Both families significant, advantage-std smaller at N=3 -- the critic develops a stronger "
            "persisting belief AND the implicit amplification hypothesis is supported; a mixed, "
            "two-pronged mechanism"
        )
    elif critic_effect_30 and not adv_effect_30:
        reading = (
            "Critic-probe family significant, advantage-std family not -- the critic itself persists more "
            "strongly at N=3, implicating the critic as (at least part of) the growth's locus, independent "
            "of normalization dynamics"
        )
    elif not critic_effect_30 and adv_effect_30 and adv_n3_smaller:
        reading = (
            "Advantage-std family significant (N=3 smaller), critic-probe family not -- supports the "
            "implicit-amplification hypothesis without the critic itself persisting more"
        )
    elif not critic_effect_30 and not adv_effect_30:
        reading = (
            "Neither family significant -- extends the 'not this component' pattern to a fourth and fifth "
            "probe; the mechanism remains unlocalized by any probe tried in this chain"
        )
    else:
        reading = "Mixed or unexpected-direction result; reported descriptively rather than forced into either narrative"

    lines = [
        "# Locating PPO's Growth Anomaly: Critic Head and Advantage-Normalization Dynamics",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in "
        "docs/symbolic_stabilization_ppo_gae_lambda_critic_and_advantage_trajectory.md before this data "
        "was collected. 30 seeds per condition (N=1, N=3), decorrelate arm only, target_symbol=0, "
        "validity=0.95, gae_lambda=0.0. Two independent families, each Holm-corrected across its own "
        "3 checkpoints (blocks 5, 15, 30).",
        "",
        "## Critic-probe family: retained/grown critic value-difference fraction",
        "",
        "| block | N=1 | N=3 | t | raw p | holm p | Cohen's d | has effect |",
        "|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in critic_family:
        lines.append(
            f"| {r['block']} | {r['n1_value']:.4f} | {r['n3_value']:.4f} | "
            f"{r['t_stat']:.3f} | {r['p_value']:.4f} | {r['holm_adjusted_p']:.4f} | {r['cohens_d']:.3f} | {r['has_effect']} |"
        )
    lines.extend(
        [
            "",
            "## Advantage-std family: raw (pre-normalization) advantage batch standard deviation",
            "",
            "| block | N=1 | N=3 | t | raw p | holm p | Cohen's d | has effect |",
            "|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for r in adv_family:
        lines.append(
            f"| {r['block']} | {r['n1_value']:.4f} | {r['n3_value']:.4f} | "
            f"{r['t_stat']:.3f} | {r['p_value']:.4f} | {r['holm_adjusted_p']:.4f} | {r['cohens_d']:.3f} | {r['has_effect']} |"
        )
    lines.extend(
        [
            "",
            "## Secondary, descriptive only: raw advantage batch mean",
            "",
            "| block | N=1 mean | N=3 mean |",
            "|---:|---:|---:|",
        ]
    )
    for r in adv_mean_rows:
        lines.append(f"| {r['block']} | {r['n1_adv_mean']:.6f} | {r['n3_adv_mean']:.6f} |")
    lines.extend(["", "## Reading", "", reading])
    with open(
        os.path.join(REPORTS_DIR, "symbolic_stabilization_ppo_gae_lambda_critic_and_advantage_trajectory_report.md"),
        "w",
        encoding="utf-8",
    ) as f:
        f.write("\n".join(lines) + "\n")

    return all_results, reading


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
