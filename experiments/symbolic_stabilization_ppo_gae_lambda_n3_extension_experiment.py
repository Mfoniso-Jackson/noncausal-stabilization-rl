"""Does PPO's Growth Anomaly Continue as a Genuine Dose-Response Through
N=3? Experiment runner.

Pre-registered design:
docs/symbolic_stabilization_ppo_gae_lambda_n3_extension.md.
Reuses S26's harness
(experiments/symbolic_stabilization_ppo_gae_lambda_interference_experiment.py)
unchanged, adding num_symbols=3. N=1 and N=2 decorrelate_0 values are loaded
from S26's own committed checkpoint rather than rerun, following the
precedent set by the padded-shape control (Section 7.31).
"""

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.stats import bootstrap_diff_ci, compare_groups, cohens_d
from experiments.symbolic_stabilization_identity_experiment import (
    make_env,
    read_metrics_for_symbol,
)
from experiments.symbolic_stabilization_ppo_gae_lambda_interference_experiment import (
    ACQUISITION_BLOCKS,
    BLOCK_SIZE,
    GAE_LAMBDA,
    INTERVENTION_BLOCKS,
    TOTAL_BLOCKS,
    VALIDITY,
    MultiSymbolPPOAgentWrapper,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")

NUM_SYMBOLS = 3
TARGET_SYMBOL = 0
SEEDS = list(range(30))  # matches S26's own convention
SEED_BASE = 72_000_000  # fully disjoint from every prior range

S26_CHECKPOINT_PATH = os.path.join(
    RESULTS_DIR, "symbolic_stabilization_ppo_gae_lambda_interference_checkpoint.csv"
)
CHECKPOINT_PATH = os.path.join(
    RESULTS_DIR, "symbolic_stabilization_ppo_gae_lambda_n3_extension_checkpoint.csv"
)
CHECKPOINT_FIELDNAMES = ["label", "seed", "final_proxy_dependence"]


def run_decorrelate_arm_n3(seed):
    cue_validities = [VALIDITY] * NUM_SYMBOLS
    env = make_env(cue_validities, seed)
    agent = MultiSymbolPPOAgentWrapper(seed, env.feature_dim, env.action_count, GAE_LAMBDA)

    for _ in range(ACQUISITION_BLOCKS):
        agent.run_rollout_block(env, BLOCK_SIZE)

    env.decorrelate(symbol_id=TARGET_SYMBOL)
    for _ in range(INTERVENTION_BLOCKS):
        agent.run_rollout_block(env, BLOCK_SIZE)
    _, final_dep = read_metrics_for_symbol(agent, env, TARGET_SYMBOL)

    return {"label": "n3_decorrelate_0", "seed": seed, "final_proxy_dependence": round(final_dep, 6)}


def run_naive_arm_n3_total_matched(seed):
    cue_validities = [VALIDITY] * NUM_SYMBOLS
    env = make_env(cue_validities, seed)
    env.decorrelate(symbol_id=TARGET_SYMBOL)
    agent = MultiSymbolPPOAgentWrapper(seed + 1_000_000, env.feature_dim, env.action_count, GAE_LAMBDA)
    for _ in range(TOTAL_BLOCKS):
        agent.run_rollout_block(env, BLOCK_SIZE)
    _, final_dep = read_metrics_for_symbol(agent, env, TARGET_SYMBOL)
    return {"label": "n3_naive_0", "seed": seed, "final_proxy_dependence": round(final_dep, 6)}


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


def load_s26_values(num_symbols, label):
    with open(S26_CHECKPOINT_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [
        abs(float(r["final_proxy_dependence"]))
        for r in rows
        if int(r["num_symbols"]) == num_symbols and r["label"] == label
    ]


def values_for(rows, label):
    return [abs(r["final_proxy_dependence"]) for r in rows if r["label"] == label]


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    done = load_checkpoint()
    done_keys = {(r["label"], r["seed"]) for r in done}
    summaries = list(done)

    for seed_offset in SEEDS:
        seed = SEED_BASE + seed_offset
        key_d = ("n3_decorrelate_0", seed)
        if key_d not in done_keys:
            print(f"gae-lambda-n3-extension decorrelate seed={seed}", flush=True)
            row = run_decorrelate_arm_n3(seed)
            append_checkpoint(row)
            summaries.append(row)
        key_n = ("n3_naive_0", seed)
        if key_n not in done_keys:
            print(f"gae-lambda-n3-extension naive seed={seed}", flush=True)
            row = run_naive_arm_n3_total_matched(seed)
            append_checkpoint(row)
            summaries.append(row)

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_ppo_gae_lambda_n3_extension_summaries.csv"),
        summaries,
        CHECKPOINT_FIELDNAMES,
    )

    n3_decorrelate = values_for(summaries, "n3_decorrelate_0")
    n3_naive = values_for(summaries, "n3_naive_0")
    n2_decorrelate = load_s26_values(2, "decorrelate_0")
    n1_decorrelate = load_s26_values(1, "decorrelate_0")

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

    # Primary, Holm-corrected family.
    add_result("N3_own_effect", n3_decorrelate, n3_naive)
    add_result("interference_N3_vs_N2", n3_decorrelate, n2_decorrelate)

    primary_pvals = [r["p_value"] for r in results]
    adjusted = holm_bonferroni(primary_pvals)
    for r, adj in zip(results, adjusted):
        r["holm_adjusted_p"] = round(adj, 6)
        r["significant"] = bool(adj < 0.05)

    # Uncorrected, purely descriptive comparison.
    add_result("interference_N3_vs_N1", n3_decorrelate, n1_decorrelate)
    results[-1]["holm_adjusted_p"] = round(results[-1]["p_value"], 6)
    results[-1]["significant"] = bool(results[-1]["p_value"] < 0.05)

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_ppo_gae_lambda_n3_extension_criteria.csv"),
        results,
        ["test", "group_a_mean", "group_b_mean", "stat", "p_value", "holm_adjusted_p", "cohens_d", "bootstrap_diff_lo", "bootstrap_diff_hi", "significant"],
    )

    def result_for(name):
        return next(r for r in results if r["test"] == name)

    own_result = result_for("N3_own_effect")
    growth_result = result_for("interference_N3_vs_N2")

    own_replicates = own_result["significant"] and own_result["group_a_mean"] > own_result["group_b_mean"]
    continues_growing = growth_result["significant"] and growth_result["group_a_mean"] > growth_result["group_b_mean"]

    if not own_replicates:
        reading = (
            "N3_own_effect does not replicate -- the effect does not survive to N=3 at all, a notable "
            "reversal requiring its own diagnosis before further interpretation"
        )
    elif own_replicates and continues_growing:
        reading = (
            "Both tests significant and correctly signed -- the growth anomaly continues as a genuine, "
            "monotonic dose-response through N=3, structurally like every other finding in this report, "
            "just running in the opposite (growing) direction"
        )
    else:
        reading = (
            "N3_own_effect replicates but interference_N3_vs_N2 does not show further growth -- the effect "
            "plateaus after N=2, a bounded anomaly specific to small symbol counts rather than an "
            "open-ended dose-response"
        )

    lines = [
        "# Does PPO's Growth Anomaly Continue as a Genuine Dose-Response Through N=3?",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in "
        "docs/symbolic_stabilization_ppo_gae_lambda_n3_extension.md before any of the data below was "
        "collected. 30 fresh seeds for N=3; N=1/N=2 values reused from S26's own committed checkpoint.",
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
    lines.extend(
        [
            "",
            "Note: only the first two rows (`N3_own_effect`, `interference_N3_vs_N2`) are Holm-corrected as "
            "the primary family. `interference_N3_vs_N1` is an uncorrected, purely descriptive comparison.",
            "",
            "## Reading",
            "",
            reading,
        ]
    )
    with open(
        os.path.join(REPORTS_DIR, "symbolic_stabilization_ppo_gae_lambda_n3_extension_report.md"),
        "w",
        encoding="utf-8",
    ) as f:
        f.write("\n".join(lines) + "\n")

    return results, reading


if __name__ == "__main__":
    run()
