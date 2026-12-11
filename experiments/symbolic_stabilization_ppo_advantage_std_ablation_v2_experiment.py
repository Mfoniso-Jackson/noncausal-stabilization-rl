"""A Narrower Causal Ablation: Pin the Divisor Only During Intervention.
Experiment runner.

Pre-registered design:
docs/symbolic_stabilization_ppo_advantage_std_ablation_v2.md.
Reuses S26's rollout/environment logic
(experiments/symbolic_stabilization_ppo_gae_lambda_interference_experiment.py).
Unlike the first two attempts
(experiments/symbolic_stabilization_ppo_advantage_std_ablation_experiment.py,
..._repeat_experiment.py), which pinned fixed_adv_std for the entire run,
this version trains acquisition with each condition's own natural
adaptive normalization (fixed_adv_std=None) and only pins the shared
divisor once env.decorrelate() is called, for the intervention blocks
alone -- no change to agents/ppo_agent.py::PPOAgent is needed, since
fixed_adv_std is already read fresh on every update() call.
"""

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.ppo_agent import PPOAgent
from analysis.stats import bootstrap_diff_ci, compare_groups, cohens_d, holm_bonferroni
from experiments.symbolic_stabilization_identity_experiment import (
    make_env,
    read_metrics_for_symbol,
)
from experiments.symbolic_stabilization_ppo_advantage_std_ablation_experiment import FIXED_ADV_STD
from experiments.symbolic_stabilization_ppo_gae_lambda_interference_experiment import (
    ACQUISITION_BLOCKS,
    BLOCK_SIZE,
    GAE_LAMBDA,
    INTERVENTION_BLOCKS,
    VALIDITY,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")

TARGET_SYMBOL = 0
SEEDS = list(range(30))
SEED_BASE_N1 = 84_000_000
SEED_BASE_N3 = 85_000_000

CHECKPOINT_PATH = os.path.join(RESULTS_DIR, "symbolic_stabilization_ppo_advantage_std_ablation_v2_checkpoint.csv")
CHECKPOINT_FIELDNAMES = ["label", "num_symbols", "seed", "final_proxy_dependence"]


class InterventionOnlyFixedStdWrapper:
    """Same rollout/update logic as
    symbolic_stabilization_ppo_gae_lambda_interference_experiment.py::MultiSymbolPPOAgentWrapper.
    Acquisition trains with the agent's own natural adaptive advantage
    normalization (fixed_adv_std stays None); call pin_fixed_std() once,
    right after env.decorrelate(), to switch to the shared fixed divisor
    for every subsequent run_rollout_block() call."""

    def __init__(self, seed, feature_dim, action_count, gae_lambda):
        self.agent = PPOAgent(feature_dim=feature_dim, action_dim=action_count, seed=seed, gae_lambda=gae_lambda)

    def pin_fixed_std(self, value):
        self.agent.fixed_adv_std = value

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


def run_decorrelate_arm(num_symbols, seed):
    cue_validities = [VALIDITY] * num_symbols
    env = make_env(cue_validities, seed)
    agent = InterventionOnlyFixedStdWrapper(seed, env.feature_dim, env.action_count, GAE_LAMBDA)

    for _ in range(ACQUISITION_BLOCKS):
        agent.run_rollout_block(env, BLOCK_SIZE)

    env.decorrelate(symbol_id=TARGET_SYMBOL)
    agent.pin_fixed_std(FIXED_ADV_STD)
    for _ in range(INTERVENTION_BLOCKS):
        agent.run_rollout_block(env, BLOCK_SIZE)
    _, final_dep = read_metrics_for_symbol(agent, env, TARGET_SYMBOL)
    return {"label": "decorrelate_0", "num_symbols": num_symbols, "seed": seed, "final_proxy_dependence": round(final_dep, 6)}


def run_naive_arm_total_matched(num_symbols, seed):
    cue_validities = [VALIDITY] * num_symbols
    env = make_env(cue_validities, seed)
    env.decorrelate(symbol_id=TARGET_SYMBOL)
    agent = InterventionOnlyFixedStdWrapper(seed + 1_000_000, env.feature_dim, env.action_count, GAE_LAMBDA)
    # The naive arm's environment is already decorrelated throughout (it
    # has no real acquisition phase), but it must still be pinned for
    # exactly INTERVENTION_BLOCKS, not its full TOTAL_BLOCKS -- otherwise
    # it would spend more blocks under the (potentially learning-dynamics-
    # altering) fixed divisor than the decorrelate arm does, confounding
    # the own-effect comparison with an unmatched pinned-block count
    # rather than isolating the intervention-phase normalization channel
    # alone. So its first ACQUISITION_BLOCKS run unpinned (matching the
    # decorrelate arm's pinned/unpinned split exactly), then its last
    # INTERVENTION_BLOCKS run pinned, for the same total TOTAL_BLOCKS
    # episode budget as before.
    for _ in range(ACQUISITION_BLOCKS):
        agent.run_rollout_block(env, BLOCK_SIZE)
    agent.pin_fixed_std(FIXED_ADV_STD)
    for _ in range(INTERVENTION_BLOCKS):
        agent.run_rollout_block(env, BLOCK_SIZE)
    _, final_dep = read_metrics_for_symbol(agent, env, TARGET_SYMBOL)
    return {"label": "naive_0", "num_symbols": num_symbols, "seed": seed, "final_proxy_dependence": round(final_dep, 6)}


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
                print(f"adv-std-ablation-v2 N={num_symbols} decorrelate seed={seed}", flush=True)
                row = run_decorrelate_arm(num_symbols, seed)
                append_checkpoint(row)
                summaries.append(row)
            key_n = ("naive_0", num_symbols, seed)
            if key_n not in done_keys:
                print(f"adv-std-ablation-v2 N={num_symbols} naive seed={seed}", flush=True)
                row = run_naive_arm_total_matched(num_symbols, seed)
                append_checkpoint(row)
                summaries.append(row)

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_ppo_advantage_std_ablation_v2_summaries.csv"),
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
        os.path.join(RESULTS_DIR, "symbolic_stabilization_ppo_advantage_std_ablation_v2_criteria.csv"),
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

    if not (n1_own_ok and n3_own_ok):
        reading = (
            "A manipulation check failed again, even with the narrower intervention-only design -- this "
            "rules out 'whole-run disruption' as the full explanation for the prior attempts' failures, and "
            "calls for retiring this specific ablation approach rather than a third redesign. The causal "
            "question is reported as not resolvable by directly pinning the divisor at all."
        )
    elif not still_growing:
        reading = (
            "Both manipulation checks pass and the growth anomaly is not significant (or reverses) once the "
            "intervention-phase divisor is pinned equal across conditions -- the advantage-std channel, "
            "isolated to the intervention phase, is causally necessary: Section 7.35's mechanism is "
            "confirmed causally, not just observationally."
        )
    else:
        reading = (
            "Both manipulation checks pass but the growth anomaly survives with the intervention-phase "
            "divisor pinned equal -- the advantage-std channel is not sufficient on its own; something else "
            "drives the anomaly. Reported as a genuine falsification of the causal reading."
        )

    lines = [
        "# A Narrower Causal Ablation: Pin the Divisor Only During Intervention",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in "
        "docs/symbolic_stabilization_ppo_advantage_std_ablation_v2.md before any of the data below was "
        "collected. 30 fresh seeds per condition; acquisition trains with each condition's own natural "
        "adaptive normalization; only the intervention phase pins both N=1 and N=3 to the identical fixed "
        f"divisor ({FIXED_ADV_STD}).",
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
        os.path.join(REPORTS_DIR, "symbolic_stabilization_ppo_advantage_std_ablation_v2_report.md"),
        "w",
        encoding="utf-8",
    ) as f:
        f.write("\n".join(lines) + "\n")

    return results, reading


if __name__ == "__main__":
    run()
