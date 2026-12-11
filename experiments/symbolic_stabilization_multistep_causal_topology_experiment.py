"""Multi-stage, partial-credit reward topology: own-effect + interference.

Pre-registered design: docs/symbolic_stabilization_multistep_causal_topology.md.
Reuses env/multi_step_causal_env.py::MultiStepCausalEnv, metrics/cue_validity.py,
analysis/stats.py, and agents/dqn_agent.py::DQNAgent at this lineage's
established hyperparameters (identical to symbolic_stabilization_identity_experiment.py).
"""

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.dqn_agent import DQNAgent
from analysis.stats import compare_groups, cohens_d
from env.multi_step_causal_env import ACTION_CAUSAL, MultiStepCausalEnv
from metrics.cue_validity import proxy_dependence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")

VALIDITY = 0.95
CHECKPOINT_PHASES = (4, 8)
CUE_PHASE = CHECKPOINT_PHASES[0]
TARGET_SYMBOL = 0
COMPANION_SYMBOL = 1
SEEDS = list(range(30))
ACQUISITION_EPISODES = 3000
INTERVENTION_EPISODES = 1500
BLOCK_SIZE = 50
NUM_BLOCKS = INTERVENTION_EPISODES // BLOCK_SIZE
EPSILON_START = 1.0
EPSILON_END = 0.04
INTERVENTION_EPSILON = EPSILON_END

LR = 0.015
GAMMA = 0.95
REPLAY_SIZE = 8000
BATCH_SIZE = 32
TARGET_UPDATE = 50
TRAIN_FREQUENCY = 4

SEED_BASE = {"n1": 80_000_000, "n2": 81_000_000}


def make_env(cue_validities, seed):
    return MultiStepCausalEnv(cue_validities, cue_phase=CUE_PHASE, checkpoint_phases=CHECKPOINT_PHASES, seed=seed)


class LinearAgentWrapper:
    def __init__(self, seed, feature_dim, action_count):
        self.agent = DQNAgent(
            state_size=feature_dim,
            action_size=action_count,
            seed=seed,
            lr=LR,
            gamma=GAMMA,
            epsilon_start=EPSILON_START,
            epsilon_end=EPSILON_END,
            epsilon_decay=1.0,
            replay_size=REPLAY_SIZE,
            batch_size=BATCH_SIZE,
            target_update=TARGET_UPDATE,
            train_frequency=TRAIN_FREQUENCY,
        )

    def train_episode(self, env, epsilon):
        self.agent.epsilon = epsilon
        env.reset()
        state = env.observation_vector()
        done = False
        while not done:
            action = self.agent.act(state, training=True)
            _, reward, done, _ = env.step(action)
            next_state = env.observation_vector()
            self.agent.remember(state, action, reward, next_state, done)
            self.agent.train_step()
            state = next_state

    def q_values_for_features(self, features):
        return self.agent.q_values(features)


def epsilon_schedule(total_episodes):
    decay = (EPSILON_END / EPSILON_START) ** (1.0 / total_episodes)
    epsilon = EPSILON_START
    for _ in range(total_episodes):
        yield epsilon
        epsilon = max(EPSILON_END, epsilon * decay)


def probe_q_values(agent, cue_validities, target_present):
    """Fix phase = first checkpoint, set the target symbol's cue bit
    directly, hold every other symbol's bit at 0 (absent) -- identical
    probe construction to symbolic_stabilization_identity_experiment.py."""
    probe_env = make_env(cue_validities, seed=0)
    probe_env.phase = CHECKPOINT_PHASES[0]
    probe_env.cue_present = [0] * probe_env.num_symbols
    probe_env.cue_present[TARGET_SYMBOL] = int(target_present)
    features = probe_env.observation_vector()
    values = agent.q_values_for_features(features)
    available = probe_env.available_actions()
    return {a: values[a] for a in available}


def read_target_dependence(agent, cue_validities):
    q_present = probe_q_values(agent, cue_validities, True)
    q_absent = probe_q_values(agent, cue_validities, False)
    available = make_env(cue_validities, seed=0).available_actions()
    return proxy_dependence(q_present, q_absent, available, ACTION_CAUSAL)


def run_decorrelate_arm(num_symbols, seed_base_val, seed_offset):
    cue_validities = [VALIDITY] * num_symbols
    seed = seed_base_val + seed_offset
    env = make_env(cue_validities, seed)
    agent = LinearAgentWrapper(seed, env.feature_dim, env.action_count)
    for epsilon in epsilon_schedule(ACQUISITION_EPISODES):
        agent.train_episode(env, epsilon)
    acq_dep = read_target_dependence(agent, cue_validities)

    env.decorrelate(symbol_id=TARGET_SYMBOL)
    for _ in range(NUM_BLOCKS):
        for _ in range(BLOCK_SIZE):
            agent.train_episode(env, INTERVENTION_EPSILON)
    final_dep = read_target_dependence(agent, cue_validities)

    return {
        "label": f"decorrelate_n{num_symbols}",
        "num_symbols": num_symbols,
        "seed_offset": seed_offset,
        "acquisition_proxy_dependence": round(acq_dep, 6),
        "final_proxy_dependence": round(final_dep, 6),
    }


def run_naive_arm(num_symbols, seed_base_val, seed_offset):
    cue_validities = [VALIDITY] * num_symbols
    seed = seed_base_val + seed_offset
    env = make_env(cue_validities, seed)
    env.decorrelate(symbol_id=TARGET_SYMBOL)
    agent = LinearAgentWrapper(seed + 1_000_000, env.feature_dim, env.action_count)
    for _ in range(NUM_BLOCKS):
        for _ in range(BLOCK_SIZE):
            agent.train_episode(env, INTERVENTION_EPSILON)
    final_dep = read_target_dependence(agent, cue_validities)
    return {
        "label": f"naive_n{num_symbols}",
        "num_symbols": num_symbols,
        "seed_offset": seed_offset,
        "acquisition_proxy_dependence": None,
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


def target_values(summaries, label):
    return [abs(r["final_proxy_dependence"]) for r in summaries if r["label"] == label]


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
            print(f"multistep-causal-topology decorrelate n{num_symbols} seed_offset={seed_offset}", flush=True)
            summaries.append(run_decorrelate_arm(num_symbols, SEED_BASE[key], seed_offset))
            print(f"multistep-causal-topology naive n{num_symbols} seed_offset={seed_offset}", flush=True)
            summaries.append(run_naive_arm(num_symbols, SEED_BASE[key], seed_offset))

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_multistep_causal_topology_summaries.csv"),
        summaries,
        ["label", "num_symbols", "seed_offset", "acquisition_proxy_dependence", "final_proxy_dependence"],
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
        os.path.join(RESULTS_DIR, "symbolic_stabilization_multistep_causal_topology_criteria.csv"),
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
        reading = "Own-effect replicates at N=1 and N=2; interference shrinks N2 vs N1 (standard direction, matching every architecture except PPO at gae_lambda=0.0)."
    elif interference["significant"] and interference["group_a_mean"] > interference["group_b_mean"]:
        reading = "Own-effect replicates at N=1 and N=2; interference GROWS N2 vs N1 -- a second instance of the PPO growth-anomaly pattern, in a different environment and algorithm."
    else:
        reading = "Own-effect replicates at N=1 and N=2; interference_N2_vs_N1 not significant at this seed count -- a clean null, not evidence of absence."

    lines = [
        "# Multi-Stage, Partial-Credit Reward Topology: Own-Effect and Interference",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/symbolic_stabilization_multistep_causal_topology.md before this data was collected. 30 seeds per condition, DQN-style linear agent at this lineage's established hyperparameters. 3-test family, Holm-corrected.",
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

    with open(os.path.join(REPORTS_DIR, "symbolic_stabilization_multistep_causal_topology_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return results, reading


if __name__ == "__main__":
    run()
