"""Symbolic Stabilization: Persistence-by-Symbol-Identity experiment runner.

Pre-registered design: docs/symbolic_stabilization_identity_experiment.md.
Reuses env/multi_symbol_cue_validity_env.py::MultiSymbolCueValidityEnv,
metrics/cue_validity.py, analysis/stats.py, and agents/dqn_agent.py::DQNAgent
(the same algorithm as linear_raw elsewhere in this project, parameterized
for this environment's feature_dim/action_count).
"""

import csv
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.dqn_agent import DQNAgent
from analysis.stats import compare_groups, cohens_d
from env.multi_symbol_cue_validity_env import ACTION_CAUSAL, MultiSymbolCueValidityEnv
from metrics.cue_validity import cue_dependence_score, proxy_dependence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")
SINGLE_SYMBOL_SUMMARY_CSV = os.path.join(RESULTS_DIR, "cue_validity_proxy_dependence_summaries.csv")

VALIDITY = 0.95
TARGET_PHASE = 4
SEEDS = list(range(15))
ACQUISITION_EPISODES = 3000
INTERVENTION_EPISODES = 1500
BLOCK_SIZE = 50
NUM_BLOCKS = INTERVENTION_EPISODES // BLOCK_SIZE
EPSILON_START = 1.0
EPSILON_END = 0.04
INTERVENTION_EPSILON = EPSILON_END

# Matched exactly to this lineage's established linear_raw hyperparameters.
LR = 0.015
GAMMA = 0.95
REPLAY_SIZE = 8000
BATCH_SIZE = 32
TARGET_UPDATE = 50
TRAIN_FREQUENCY = 4


def make_env(cue_validities, seed):
    return MultiSymbolCueValidityEnv(cue_validities, cue_phase=TARGET_PHASE, target_phase=TARGET_PHASE, seed=seed)


class MultiSymbolLinearAgentWrapper:
    """Same algorithm as LinearAgentWrapper elsewhere in this project
    (agents/dqn_agent.py::DQNAgent with this lineage's established
    hyperparameters), parameterized for this environment's feature_dim
    and action_count rather than the single-symbol environment's fixed
    6 features / 4 actions."""

    def __init__(self, seed, feature_dim, action_count):
        self.agent = DQNAgent(
            state_size=feature_dim,
            action_size=action_count,
            seed=seed,
            lr=LR,
            gamma=GAMMA,
            epsilon_start=EPSILON_START,
            epsilon_end=EPSILON_END,
            epsilon_decay=1.0,  # overridden externally per call; see train_episode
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


def probe_q_values(agent, env_template, target_symbol, target_present):
    """Exact probe: fix phase = target_phase, set the target symbol's cue
    bit directly, hold every other symbol's bit at 0 (absent) as the
    reference condition."""
    probe_env = make_env(env_template.cue_validities, seed=0)
    probe_env.phase = TARGET_PHASE
    probe_env.cue_present = [0] * probe_env.num_symbols
    probe_env.cue_present[target_symbol] = int(target_present)
    features = probe_env.observation_vector()
    values = agent.q_values_for_features(features)
    available = probe_env.available_actions()
    return {a: values[a] for a in available}, probe_env


def read_metrics_for_symbol(agent, env_template, target_symbol):
    q_present, probe_env = probe_q_values(agent, env_template, target_symbol, True)
    q_absent, _ = probe_q_values(agent, env_template, target_symbol, False)
    available = probe_env.available_actions()
    cue_action = probe_env.cue_action(target_symbol)
    other_actions = tuple(a for a in available if a not in (ACTION_CAUSAL, cue_action))
    cds = cue_dependence_score(q_present, available, ACTION_CAUSAL, cue_action, other_actions)
    dep = proxy_dependence(q_present, q_absent, available, ACTION_CAUSAL)
    return cds, dep


def run_decorrelate_arm(target_symbol, other_symbol, seed):
    env = make_env([VALIDITY, VALIDITY], seed)
    agent = MultiSymbolLinearAgentWrapper(seed, env.feature_dim, env.action_count)
    for epsilon in epsilon_schedule(ACQUISITION_EPISODES):
        agent.train_episode(env, epsilon)
    _, acq_dep_target = read_metrics_for_symbol(agent, env, target_symbol)
    _, acq_dep_other = read_metrics_for_symbol(agent, env, other_symbol)

    env.decorrelate(symbol_id=target_symbol)
    for _ in range(NUM_BLOCKS):
        for _ in range(BLOCK_SIZE):
            agent.train_episode(env, INTERVENTION_EPSILON)
    _, final_dep_target = read_metrics_for_symbol(agent, env, target_symbol)
    _, final_dep_other = read_metrics_for_symbol(agent, env, other_symbol)

    return {
        "label": f"decorrelate_{target_symbol}",
        "target_symbol": target_symbol,
        "seed": seed,
        "acquisition_proxy_dependence_target": round(acq_dep_target, 6),
        "acquisition_proxy_dependence_other": round(acq_dep_other, 6),
        "final_proxy_dependence_target": round(final_dep_target, 6),
        "final_proxy_dependence_other": round(final_dep_other, 6),
    }


def run_naive_arm(target_symbol, other_symbol, seed):
    env = make_env([VALIDITY, VALIDITY], seed)
    env.decorrelate(symbol_id=target_symbol)
    agent = MultiSymbolLinearAgentWrapper(seed + 1_000_000, env.feature_dim, env.action_count)
    for _ in range(NUM_BLOCKS):
        for _ in range(BLOCK_SIZE):
            agent.train_episode(env, INTERVENTION_EPSILON)
    _, final_dep_target = read_metrics_for_symbol(agent, env, target_symbol)
    _, final_dep_other = read_metrics_for_symbol(agent, env, other_symbol)
    return {
        "label": f"naive_{target_symbol}",
        "target_symbol": target_symbol,
        "seed": seed,
        "acquisition_proxy_dependence_target": None,
        "acquisition_proxy_dependence_other": None,
        "final_proxy_dependence_target": round(final_dep_target, 6),
        "final_proxy_dependence_other": round(final_dep_other, 6),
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
    return [abs(r["final_proxy_dependence_target"]) for r in summaries if r["label"] == label]


def load_single_symbol_decorrelate_values():
    expected_label = f"v{VALIDITY}_decorrelate"
    with open(SINGLE_SYMBOL_SUMMARY_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = []
    for row in rows:
        if row["agent_type"] != "linear_raw" or row["label"] != expected_label:
            continue
        out.append(abs(float(row["final_block_proxy_dependence"])))
    return out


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

    for target_symbol, other_symbol in ((0, 1), (1, 0)):
        for seed in SEEDS:
            print(f"symbolic-identity decorrelate_{target_symbol} seed={seed}", flush=True)
            summaries.append(run_decorrelate_arm(target_symbol, other_symbol, seed))
            print(f"symbolic-identity naive_{target_symbol} seed={seed}", flush=True)
            summaries.append(run_naive_arm(target_symbol, other_symbol, seed))

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_identity_summaries.csv"),
        summaries,
        ["label", "target_symbol", "seed", "acquisition_proxy_dependence_target", "acquisition_proxy_dependence_other", "final_proxy_dependence_target", "final_proxy_dependence_other"],
    )

    results = []
    for target_symbol in (0, 1):
        decorrelate = target_values(summaries, f"decorrelate_{target_symbol}")
        naive = target_values(summaries, f"naive_{target_symbol}")
        test = compare_groups(decorrelate, naive)
        d = cohens_d(decorrelate, naive)
        results.append(
            {
                "test": f"own_effect_symbol_{target_symbol}",
                "group_a_mean": round(mean(decorrelate), 6),
                "group_b_mean": round(mean(naive), 6),
                "t_stat": round(float(test["t_stat"]), 6),
                "p_value": round(float(test["p_value"]), 6),
                "cohens_d": round(float(d), 6),
            }
        )

    decorrelate_0 = target_values(summaries, "decorrelate_0")
    single_symbol = load_single_symbol_decorrelate_values()
    key_test = compare_groups(decorrelate_0, single_symbol)
    key_d = cohens_d(decorrelate_0, single_symbol)
    results.append(
        {
            "test": "two_symbol_vs_single_symbol",
            "group_a_mean": round(mean(decorrelate_0), 6),
            "group_b_mean": round(mean(single_symbol), 6),
            "t_stat": round(float(key_test["t_stat"]), 6),
            "p_value": round(float(key_test["p_value"]), 6),
            "cohens_d": round(float(key_d), 6),
        }
    )

    decorrelate_1 = target_values(summaries, "decorrelate_1")
    symmetry_test = compare_groups(decorrelate_0, decorrelate_1)
    symmetry_d = cohens_d(decorrelate_0, decorrelate_1)
    results.append(
        {
            "test": "symmetry_check_symbol0_vs_symbol1",
            "group_a_mean": round(mean(decorrelate_0), 6),
            "group_b_mean": round(mean(decorrelate_1), 6),
            "t_stat": round(float(symmetry_test["t_stat"]), 6),
            "p_value": round(float(symmetry_test["p_value"]), 6),
            "cohens_d": round(float(symmetry_d), 6),
        }
    )

    adjusted = holm_bonferroni([r["p_value"] for r in results])
    for r, adj in zip(results, adjusted):
        r["holm_adjusted_p"] = round(adj, 6)
        r["significant"] = bool(adj < 0.05)

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_identity_criteria.csv"),
        results,
        ["test", "group_a_mean", "group_b_mean", "t_stat", "p_value", "holm_adjusted_p", "cohens_d", "significant"],
    )

    def result_for(name):
        return next(r for r in results if r["test"] == name)

    own0 = result_for("own_effect_symbol_0")
    own1 = result_for("own_effect_symbol_1")
    key = result_for("two_symbol_vs_single_symbol")
    symmetry = result_for("symmetry_check_symbol0_vs_symbol1")

    lines = [
        "# Symbolic Stabilization: Persistence-by-Symbol-Identity Experiment",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/symbolic_stabilization_identity_experiment.md before any of the data below was collected. Holm-Bonferroni correction applied across the full 4-test family.",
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

    own0_supported = own0["significant"] and own0["group_a_mean"] > own0["group_b_mean"]
    own1_supported = own1["significant"] and own1["group_a_mean"] > own1["group_b_mean"]

    lines.extend(
        [
            "",
            "## Verdict",
            f"Own-effect replication, symbol 0 (decorrelate_0 > naive_0, corrected): {own0_supported}.",
            f"Own-effect replication, symbol 1 (decorrelate_1 > naive_1, corrected): {own1_supported}.",
            f"Two-symbol vs. single-symbol magnitude differs (corrected): {key['significant']}. "
            f"Two-symbol decorrelate_0 mean={key['group_a_mean']:.4f} vs. single-symbol linear_raw v=0.95 decorrelate mean={key['group_b_mean']:.4f}, Cohen's d={key['cohens_d']:.3f}.",
            f"Symmetry check (symbol 0 vs. symbol 1 decorrelate effect, corrected): different={symmetry['significant']} (expected: False).",
        ]
    )
    with open(os.path.join(REPORTS_DIR, "symbolic_stabilization_identity_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return results


if __name__ == "__main__":
    run()
