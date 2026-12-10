"""Symbolic Stabilization: Does Capacity-Sharing Interference Generalize
to PPO at gae_lambda=0.0? Testing S26, experiment runner.

Pre-registered design: docs/symbolic_stabilization_ppo_gae_lambda_interference.md.
Reuses env/multi_symbol_cue_validity_env.py,
experiments/symbolic_stabilization_identity_experiment.py's
make_env/read_metrics_for_symbol, and the same total-episode-matched
naive control as experiments/symbolic_stabilization_ppo_architecture_experiment.py
(S18), unchanged, except gae_lambda is fixed to 0.0 (confirmed as a
genuine, non-null single-symbol baseline in
docs/research_report.md Sections 7.12-7.16) instead of the default
0.95 used throughout S18.
"""

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.ppo_agent import PPOAgent
from analysis.stats import bootstrap_diff_ci, compare_groups, cohens_d
from experiments.symbolic_stabilization_identity_experiment import (
    make_env,
    read_metrics_for_symbol,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")

VALIDITY = 0.95
GAE_LAMBDA = 0.0
NUM_SYMBOLS_LEVELS = [1, 2]
SEEDS = list(range(30))  # matches S18's own PPO-specific precedent
ACQUISITION_EPISODES = 800
INTERVENTION_EPISODES = 1500
TOTAL_EPISODES = ACQUISITION_EPISODES + INTERVENTION_EPISODES
BLOCK_SIZE = 50
ACQUISITION_BLOCKS = ACQUISITION_EPISODES // BLOCK_SIZE
INTERVENTION_BLOCKS = INTERVENTION_EPISODES // BLOCK_SIZE
TOTAL_BLOCKS = TOTAL_EPISODES // BLOCK_SIZE

CHECKPOINT_PATH = os.path.join(RESULTS_DIR, "symbolic_stabilization_ppo_gae_lambda_interference_checkpoint.csv")
CHECKPOINT_FIELDNAMES = ["label", "num_symbols", "target_symbol", "seed", "final_proxy_dependence"]


class MultiSymbolPPOAgentWrapper:
    """Same algorithm as agents/ppo_agent.py::PPOAgent, with gae_lambda
    exposed (unlike experiments/symbolic_stabilization_ppo_architecture_experiment.py's
    version, which uses PPOAgent's default throughout S18)."""

    def __init__(self, seed, feature_dim, action_count, gae_lambda):
        self.agent = PPOAgent(feature_dim=feature_dim, action_dim=action_count, seed=seed, gae_lambda=gae_lambda)

    def run_rollout_block(self, env, num_episodes):
        for _ in range(num_episodes):
            env.reset()
            state = env.observation_vector()
            done = False
            while not done:
                action = self.agent.act(state)
                _, reward, done, _ = env.step(action)
                self.agent.record_outcome(reward, done)
                state = env.observation_vector()
        self.agent.update(last_value=0.0)

    def q_values_for_features(self, features):
        return self.agent.policy_logits_for_features(features)


def seed_base(num_symbols_index, seed):
    return 70_000_000 + num_symbols_index * 10_000 + seed


def run_decorrelate_arm(num_symbols, target_symbol, seed):
    cue_validities = [VALIDITY] * num_symbols
    env = make_env(cue_validities, seed)
    agent = MultiSymbolPPOAgentWrapper(seed, env.feature_dim, env.action_count, GAE_LAMBDA)

    for _ in range(ACQUISITION_BLOCKS):
        agent.run_rollout_block(env, BLOCK_SIZE)

    env.decorrelate(symbol_id=target_symbol)
    for _ in range(INTERVENTION_BLOCKS):
        agent.run_rollout_block(env, BLOCK_SIZE)
    _, final_dep = read_metrics_for_symbol(agent, env, target_symbol)

    return {
        "label": f"decorrelate_{target_symbol}",
        "num_symbols": num_symbols,
        "target_symbol": target_symbol,
        "seed": seed,
        "final_proxy_dependence": round(final_dep, 6),
    }


def run_naive_arm_total_matched(num_symbols, target_symbol, seed):
    cue_validities = [VALIDITY] * num_symbols
    env = make_env(cue_validities, seed)
    env.decorrelate(symbol_id=target_symbol)
    agent = MultiSymbolPPOAgentWrapper(seed + 1_000_000, env.feature_dim, env.action_count, GAE_LAMBDA)
    for _ in range(TOTAL_BLOCKS):
        agent.run_rollout_block(env, BLOCK_SIZE)
    _, final_dep = read_metrics_for_symbol(agent, env, target_symbol)
    return {
        "label": f"naive_{target_symbol}",
        "num_symbols": num_symbols,
        "target_symbol": target_symbol,
        "seed": seed,
        "final_proxy_dependence": round(final_dep, 6),
    }


def mean(values):
    values = list(values)
    return sum(values) / max(1, len(values))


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
        r["target_symbol"] = int(r["target_symbol"])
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


def values_for(summaries, num_symbols, label):
    return [abs(r["final_proxy_dependence"]) for r in summaries if r["num_symbols"] == num_symbols and r["label"] == label]


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    done = load_checkpoint()
    done_keys = {(r["label"], r["num_symbols"], r["target_symbol"], r["seed"]) for r in done}
    summaries = list(done)

    for num_symbols_index, num_symbols in enumerate(NUM_SYMBOLS_LEVELS):
        for seed_offset in SEEDS:
            seed = seed_base(num_symbols_index, seed_offset)
            key_d = ("decorrelate_0", num_symbols, 0, seed)
            if key_d not in done_keys:
                print(f"gae-lambda-interference N={num_symbols} decorrelate_0 seed={seed}", flush=True)
                row = run_decorrelate_arm(num_symbols, 0, seed)
                append_checkpoint(row)
                summaries.append(row)
            key_n = ("naive_0", num_symbols, 0, seed)
            if key_n not in done_keys:
                print(f"gae-lambda-interference N={num_symbols} naive_0 seed={seed}", flush=True)
                row = run_naive_arm_total_matched(num_symbols, 0, seed)
                append_checkpoint(row)
                summaries.append(row)

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_ppo_gae_lambda_interference_summaries.csv"),
        summaries,
        CHECKPOINT_FIELDNAMES,
    )

    n1_decorrelate = values_for(summaries, 1, "decorrelate_0")
    n1_naive = values_for(summaries, 1, "naive_0")
    n2_decorrelate = values_for(summaries, 2, "decorrelate_0")
    n2_naive = values_for(summaries, 2, "naive_0")

    results = []

    test = compare_groups(n1_decorrelate, n1_naive)
    d = cohens_d(n1_decorrelate, n1_naive)
    boot_lo, boot_hi, _ = bootstrap_diff_ci(n1_decorrelate, n1_naive, seed=0)
    results.append({"test": "N1_own_effect", "group_a_mean": round(mean(n1_decorrelate), 6), "group_b_mean": round(mean(n1_naive), 6), "stat": round(float(test["t_stat"]), 6), "p_value": round(float(test["p_value"]), 6), "cohens_d": round(float(d), 6), "bootstrap_diff_lo": round(boot_lo, 6), "bootstrap_diff_hi": round(boot_hi, 6)})

    test = compare_groups(n2_decorrelate, n2_naive)
    d = cohens_d(n2_decorrelate, n2_naive)
    boot_lo, boot_hi, _ = bootstrap_diff_ci(n2_decorrelate, n2_naive, seed=0)
    results.append({"test": "N2_own_effect", "group_a_mean": round(mean(n2_decorrelate), 6), "group_b_mean": round(mean(n2_naive), 6), "stat": round(float(test["t_stat"]), 6), "p_value": round(float(test["p_value"]), 6), "cohens_d": round(float(d), 6), "bootstrap_diff_lo": round(boot_lo, 6), "bootstrap_diff_hi": round(boot_hi, 6)})

    test = compare_groups(n2_decorrelate, n1_decorrelate)
    d = cohens_d(n2_decorrelate, n1_decorrelate)
    boot_lo, boot_hi, _ = bootstrap_diff_ci(n2_decorrelate, n1_decorrelate, seed=0)
    results.append({"test": "interference_N2_vs_N1", "group_a_mean": round(mean(n2_decorrelate), 6), "group_b_mean": round(mean(n1_decorrelate), 6), "stat": round(float(test["t_stat"]), 6), "p_value": round(float(test["p_value"]), 6), "cohens_d": round(float(d), 6), "bootstrap_diff_lo": round(boot_lo, 6), "bootstrap_diff_hi": round(boot_hi, 6)})

    adjusted = holm_bonferroni([r["p_value"] for r in results])
    for r, adj in zip(results, adjusted):
        r["holm_adjusted_p"] = round(adj, 6)
        r["significant"] = bool(adj < 0.05)

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_ppo_gae_lambda_interference_criteria.csv"),
        results,
        ["test", "group_a_mean", "group_b_mean", "stat", "p_value", "holm_adjusted_p", "cohens_d", "bootstrap_diff_lo", "bootstrap_diff_hi", "significant"],
    )

    def result_for(name):
        return next(r for r in results if r["test"] == name)

    n1_result = result_for("N1_own_effect")
    n2_result = result_for("N2_own_effect")

    n1_replicates = n1_result["significant"] and n1_result["group_a_mean"] > n1_result["group_b_mean"]
    n2_significant = n2_result["significant"] and n2_result["group_a_mean"] > n2_result["group_b_mean"]

    if not n1_replicates:
        reading = "N1 does not replicate the gae_lambda=0.0 baseline in this multi-symbol environment -- N2 is not interpretable; diagnosis needed before any interference claim"
    elif n1_replicates and not n2_significant:
        reading = "N1 replicates, N2 is null -- capacity-sharing interference fully extinguishes the gae_lambda=0.0 effect, paralleling neural_raw's full-extinction pattern at a third architecture"
    else:
        reading = "N1 and N2 both replicate -- capacity-sharing interference generalizes to PPO (partially, like linear_raw/recurrent_gru) if the interference_N2_vs_N1 test is also significant in the shrinking direction"

    lines = [
        "# Symbolic Stabilization: Does Capacity-Sharing Interference Generalize to PPO at gae_lambda=0.0? Testing S26",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/symbolic_stabilization_ppo_gae_lambda_interference.md before any of the data below was collected. 30 seeds per cell, matching S18's own PPO-specific precedent.",
        "",
        "## Results",
        "",
        "| test | group A mean | group B mean | stat | raw p | holm p | Cohen's d | bootstrap diff CI | significant |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['test']} | {r['group_a_mean']:.4f} | {r['group_b_mean']:.4f} | {r['stat']:.3f} | "
            f"{r['p_value']:.4f} | {r['holm_adjusted_p']:.4f} | {r['cohens_d']:.3f} | "
            f"[{r['bootstrap_diff_lo']:.4f}, {r['bootstrap_diff_hi']:.4f}] | {r['significant']} |"
        )
    lines.extend(
        [
            "",
            "## Reading",
            "",
            reading,
        ]
    )
    with open(os.path.join(REPORTS_DIR, "symbolic_stabilization_ppo_gae_lambda_interference_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return results, reading


if __name__ == "__main__":
    run()
