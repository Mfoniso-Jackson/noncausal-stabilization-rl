"""Continuous hidden state, observation, and action: own-effect + interference.

Pre-registered design: docs/symbolic_stabilization_continuous_control_topology.md.
Reuses env/continuous_control_cue_env.py::MultiSymbolContinuousControlEnv
and agents/continuous_policy_agent.py::ContinuousPolicyAgent, both new
infrastructure built for this experiment; analysis/stats.py for the
statistical tests.
"""

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.continuous_policy_agent import ContinuousPolicyAgent
from analysis.stats import compare_groups, cohens_d
from env.continuous_control_cue_env import MultiSymbolContinuousControlEnv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")

VALIDITY = 0.95
TARGET_SYMBOL = 0
SEEDS = list(range(30))

BLOCK_SIZE = 32
ACQ_BLOCKS = 100
INTV_BLOCKS = 50
ACQ_STD_START = 0.6
ACQ_STD_END = 0.1
INTV_STD = ACQ_STD_END
LR = 0.01
HIDDEN_SIZE = 16

SEED_BASE = {"n1": 90_000_000, "n2": 91_000_000}


def make_env(cue_validities, seed):
    return MultiSymbolContinuousControlEnv(cue_validities, seed=seed)


def std_schedule(total_blocks, start=ACQ_STD_START, end=ACQ_STD_END):
    decay = (end / start) ** (1.0 / total_blocks)
    s = start
    for _ in range(total_blocks):
        yield s
        s = max(end, s * decay)


def action_sensitivity(agent, num_symbols, target_symbol):
    probe_plus = [0.0] * num_symbols
    probe_plus[target_symbol] = 1.0
    probe_minus = [0.0] * num_symbols
    probe_minus[target_symbol] = -1.0
    return abs(agent.mean_action(probe_plus) - agent.mean_action(probe_minus))


def run_decorrelate_arm(num_symbols, seed_base_val, seed_offset):
    cue_validities = [VALIDITY] * num_symbols
    seed = seed_base_val + seed_offset
    env = make_env(cue_validities, seed)
    agent = ContinuousPolicyAgent(num_symbols, seed=seed, lr=LR, hidden_size=HIDDEN_SIZE)
    for std in std_schedule(ACQ_BLOCKS):
        agent.train_block(env, BLOCK_SIZE, std)
    acq_sens = action_sensitivity(agent, num_symbols, TARGET_SYMBOL)

    env.decorrelate(symbol_id=TARGET_SYMBOL)
    for _ in range(INTV_BLOCKS):
        agent.train_block(env, BLOCK_SIZE, INTV_STD)
    final_sens = action_sensitivity(agent, num_symbols, TARGET_SYMBOL)

    return {
        "label": f"decorrelate_n{num_symbols}",
        "num_symbols": num_symbols,
        "seed_offset": seed_offset,
        "acquisition_action_sensitivity": round(acq_sens, 6),
        "final_action_sensitivity": round(final_sens, 6),
    }


def run_naive_arm(num_symbols, seed_base_val, seed_offset):
    cue_validities = [VALIDITY] * num_symbols
    seed = seed_base_val + seed_offset
    env = make_env(cue_validities, seed)
    env.decorrelate(symbol_id=TARGET_SYMBOL)
    agent = ContinuousPolicyAgent(num_symbols, seed=seed + 1_000_000, lr=LR, hidden_size=HIDDEN_SIZE)
    for _ in range(INTV_BLOCKS):
        agent.train_block(env, BLOCK_SIZE, INTV_STD)
    final_sens = action_sensitivity(agent, num_symbols, TARGET_SYMBOL)
    return {
        "label": f"naive_n{num_symbols}",
        "num_symbols": num_symbols,
        "seed_offset": seed_offset,
        "acquisition_action_sensitivity": None,
        "final_action_sensitivity": round(final_sens, 6),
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


def target_values(summaries, label):
    return [r["final_action_sensitivity"] for r in summaries if r["label"] == label]


def write_csv(path, rows, fieldnames):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    summaries = []

    for num_symbols, key in ((1, "n1"), (2, "n2")):
        for seed_offset in SEEDS:
            print(f"continuous-control-topology decorrelate n{num_symbols} seed_offset={seed_offset}", flush=True)
            summaries.append(run_decorrelate_arm(num_symbols, SEED_BASE[key], seed_offset))
            print(f"continuous-control-topology naive n{num_symbols} seed_offset={seed_offset}", flush=True)
            summaries.append(run_naive_arm(num_symbols, SEED_BASE[key], seed_offset))

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_continuous_control_topology_summaries.csv"),
        summaries,
        ["label", "num_symbols", "seed_offset", "acquisition_action_sensitivity", "final_action_sensitivity"],
    )

    decorrelate_n1 = target_values(summaries, "decorrelate_n1")
    naive_n1 = target_values(summaries, "naive_n1")
    decorrelate_n2 = target_values(summaries, "decorrelate_n2")
    naive_n2 = target_values(summaries, "naive_n2")

    results = []

    test = compare_groups(decorrelate_n1, naive_n1)
    results.append({
        "test": "N1_own_effect",
        "group_a_mean": round(mean(decorrelate_n1), 6),
        "group_b_mean": round(mean(naive_n1), 6),
        "t_stat": round(float(test["t_stat"]), 6),
        "p_value": round(float(test["p_value"]), 6),
        "cohens_d": round(float(cohens_d(decorrelate_n1, naive_n1)), 6),
    })

    test = compare_groups(decorrelate_n2, naive_n2)
    results.append({
        "test": "N2_own_effect",
        "group_a_mean": round(mean(decorrelate_n2), 6),
        "group_b_mean": round(mean(naive_n2), 6),
        "t_stat": round(float(test["t_stat"]), 6),
        "p_value": round(float(test["p_value"]), 6),
        "cohens_d": round(float(cohens_d(decorrelate_n2, naive_n2)), 6),
    })

    test = compare_groups(decorrelate_n2, decorrelate_n1)
    results.append({
        "test": "interference_N2_vs_N1",
        "group_a_mean": round(mean(decorrelate_n2), 6),
        "group_b_mean": round(mean(decorrelate_n1), 6),
        "t_stat": round(float(test["t_stat"]), 6),
        "p_value": round(float(test["p_value"]), 6),
        "cohens_d": round(float(cohens_d(decorrelate_n2, decorrelate_n1)), 6),
    })

    adjusted = holm_bonferroni([r["p_value"] for r in results])
    for r, adj in zip(results, adjusted):
        r["holm_adjusted_p"] = round(adj, 6)
        r["significant"] = bool(adj < 0.05)

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_continuous_control_topology_criteria.csv"),
        results,
        ["test", "group_a_mean", "group_b_mean", "t_stat", "p_value", "holm_adjusted_p", "cohens_d", "significant"],
    )

    def result_for(name):
        return next(r for r in results if r["test"] == name)

    n1_own = result_for("N1_own_effect")
    n2_own = result_for("N2_own_effect")
    interference = result_for("interference_N2_vs_N1")

    n1_supported = n1_own["significant"] and n1_own["group_a_mean"] > n1_own["group_b_mean"]
    n2_supported = n2_own["significant"] and n2_own["group_a_mean"] > n2_own["group_b_mean"]
    if not (n1_supported and n2_supported):
        reading = "At least one own-effect test did not support persistence; interference result reported but not treated as the finding."
    elif interference["significant"] and interference["group_a_mean"] < interference["group_b_mean"]:
        reading = "Own-effect replicates at N=1 and N=2 under continuous control; interference shrinks N2 vs N1 (standard direction, matching every architecture except PPO at gae_lambda=0.0)."
    elif interference["significant"] and interference["group_a_mean"] > interference["group_b_mean"]:
        reading = "Own-effect replicates at N=1 and N=2 under continuous control; interference GROWS N2 vs N1 -- a second instance of the PPO growth-anomaly pattern, in a continuous-action setting."
    else:
        reading = "Own-effect replicates at N=1 and N=2 under continuous control; interference_N2_vs_N1 not significant at this seed count -- a clean null, not evidence of absence."

    lines = [
        "# Continuous Hidden State, Observation, and Action: Own-Effect and Interference",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/symbolic_stabilization_continuous_control_topology.md before this data was collected. 30 seeds per condition, batched REINFORCE-with-baseline Gaussian-policy agent. 3-test family, Holm-corrected.",
        "",
        "## Results",
        "",
        "| test | group A mean | group B mean | t | raw p | holm p | Cohen's d | significant |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['test']} | {r['group_a_mean']:.4f} | {r['group_b_mean']:.4f} | "
            f"{r['t_stat']:.3f} | {r['p_value']:.4f} | {r['holm_adjusted_p']:.4f} | {r['cohens_d']:.3f} | {r['significant']} |"
        )

    lines.extend(["", "## Reading", reading])

    with open(os.path.join(REPORTS_DIR, "symbolic_stabilization_continuous_control_topology_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return results, reading


if __name__ == "__main__":
    run()
