"""Symbolic Stabilization: Does an Explicit Per-Symbol Representation
Change Interference? experiment runner.

Pre-registered design: docs/symbolic_stabilization_attention_architecture.md.
Reuses env/multi_symbol_cue_validity_env.py::MultiSymbolCueValidityEnv and
metrics/cue_validity.py unchanged. MultiSymbolAttentionAgentWrapper is
new: each symbol is tokenized separately (its own cue bit plus the
shared global context, but no other symbol's cue bit), embedded with a
shared weight-tied layer, combined via single-head self-attention across
symbols, mean-pooled, then read out by a small MLP head. Every
hyperparameter that can be matched to neural_raw
(experiments/symbolic_stabilization_neural_architecture_experiment.py)
is matched exactly; num_attention_heads=1 is the one new,
architecture-necessary hyperparameter.
"""

import csv
import os
import random
import sys
from collections import deque

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".mplconfig"))

import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.stats import compare_groups, cohens_d
from env.multi_symbol_cue_validity_env import ACTION_CAUSAL, MultiSymbolCueValidityEnv
from metrics.cue_validity import cue_dependence_score, proxy_dependence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")

VALIDITY = 0.95
SEEDS = list(range(15))
ACQUISITION_EPISODES = 3000
INTERVENTION_EPISODES = 1500
BLOCK_SIZE = 50
NUM_BLOCKS = INTERVENTION_EPISODES // BLOCK_SIZE
EPSILON_START = 1.0
EPSILON_END = 0.04
INTERVENTION_EPSILON = EPSILON_END

# Matched exactly to neural_raw (symbolic_stabilization_neural_architecture_experiment.py).
GAMMA = 0.95
LEARNING_RATE = 1e-3
BATCH_SIZE = 32
REPLAY_BUFFER_SIZE = 8000
TARGET_UPDATE_INTERVAL = 200
TRAIN_EVERY_STEPS = 4
HIDDEN_SIZE = 32
NUM_ATTENTION_HEADS = 1  # the one architecture-necessary addition; see pre-registration

TOKEN_DIM = 6  # [cue_bit_i, phase_norm, target_flag, pre_target_flag, sin_phase, cos_phase]

torch.set_num_threads(1)


def make_env(cue_validities, seed):
    return MultiSymbolCueValidityEnv(cue_validities, cue_phase=4, target_phase=4, seed=seed)


def tokenize(features, num_symbols):
    """Split a flat observation_vector() ([phase_norm] + cue_bits + tail)
    into num_symbols per-symbol tokens, each seeing its own cue bit plus
    the full shared global context, but no other symbol's cue bit -- the
    one architecturally load-bearing choice in this design."""
    phase_norm = features[0]
    cue_bits = features[1 : 1 + num_symbols]
    tail = features[1 + num_symbols :]  # [target_flag, pre_target_flag, sin_phase, cos_phase]
    return [[cue_bits[i], phase_norm, tail[0], tail[1], tail[2], tail[3]] for i in range(num_symbols)]


class AttentionQNet(nn.Module):
    def __init__(self, action_count, hidden_size=HIDDEN_SIZE, num_heads=NUM_ATTENTION_HEADS):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(TOKEN_DIM, hidden_size), nn.ReLU())
        self.attn = nn.MultiheadAttention(embed_dim=hidden_size, num_heads=num_heads, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_count),
        )

    def forward(self, tokens):
        # tokens: (batch, num_symbols, TOKEN_DIM)
        embedded = self.embed(tokens)
        attended, _ = self.attn(embedded, embedded, embedded)
        pooled = attended.mean(dim=1)
        return self.head(pooled)


class MultiSymbolAttentionAgentWrapper:
    def __init__(self, seed, num_symbols, action_count):
        torch.manual_seed(seed)
        self.rng = random.Random(seed)
        self.device = torch.device("cpu")
        self.num_symbols = num_symbols
        self.action_count = action_count
        self.online = AttentionQNet(action_count).to(self.device)
        self.target = AttentionQNet(action_count).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = optim.Adam(self.online.parameters(), lr=LEARNING_RATE)
        self.loss_fn = nn.SmoothL1Loss()
        self.replay = deque(maxlen=REPLAY_BUFFER_SIZE)
        self.epsilon = EPSILON_START
        self.env_steps = 0

    def act(self, state):
        if self.rng.random() < self.epsilon:
            return self.rng.randrange(self.action_count)
        tokens = tokenize(state, self.num_symbols)
        with torch.no_grad():
            x = torch.tensor([tokens], dtype=torch.float32, device=self.device)
            values = self.online(x).cpu().tolist()[0]
        best = max(values)
        best_actions = [a for a in range(self.action_count) if abs(values[a] - best) < 1e-9]
        return self.rng.choice(best_actions)

    def remember(self, state, action, reward, next_state, done):
        self.replay.append((tokenize(state, self.num_symbols), action, reward, tokenize(next_state, self.num_symbols), done))

    def train_step(self):
        self.env_steps += 1
        if self.env_steps % TRAIN_EVERY_STEPS != 0 or len(self.replay) < BATCH_SIZE:
            return
        batch = [self.replay[self.rng.randrange(len(self.replay))] for _ in range(BATCH_SIZE)]
        states, actions, rewards, next_states, dones = zip(*batch)
        states_t = torch.tensor(states, dtype=torch.float32, device=self.device)
        next_states_t = torch.tensor(next_states, dtype=torch.float32, device=self.device)
        actions_t = torch.tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
        rewards_t = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        dones_t = torch.tensor(dones, dtype=torch.float32, device=self.device)
        q_pred = self.online(states_t).gather(1, actions_t).squeeze(1)
        with torch.no_grad():
            q_next = self.target(next_states_t).max(dim=1).values
            q_target = rewards_t + (1.0 - dones_t) * GAMMA * q_next
        loss = self.loss_fn(q_pred, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 5.0)
        self.optimizer.step()
        if self.env_steps % TARGET_UPDATE_INTERVAL == 0:
            self.target.load_state_dict(self.online.state_dict())

    def q_values_for_features(self, features):
        tokens = tokenize(features, self.num_symbols)
        with torch.no_grad():
            x = torch.tensor([tokens], dtype=torch.float32, device=self.device)
            return self.online(x).cpu().tolist()[0]


def train_episode(agent, env, epsilon):
    agent.epsilon = epsilon
    env.reset()
    state = env.observation_vector()
    done = False
    while not done:
        action = agent.act(state)
        _, reward, done, _ = env.step(action)
        next_state = env.observation_vector()
        agent.remember(state, action, reward, next_state, done)
        agent.train_step()
        state = next_state


def epsilon_schedule(total_episodes):
    decay = (EPSILON_END / EPSILON_START) ** (1.0 / total_episodes)
    epsilon = EPSILON_START
    for _ in range(total_episodes):
        yield epsilon
        epsilon = max(EPSILON_END, epsilon * decay)


def read_metrics_for_symbol(agent, env_template, target_symbol):
    probe_env = make_env(env_template.cue_validities, seed=0)
    probe_env.phase = 4
    available = probe_env.available_actions()
    cue_action = probe_env.cue_action(target_symbol)
    other_actions = tuple(a for a in available if a not in (ACTION_CAUSAL, cue_action))

    probe_env.cue_present = [0] * probe_env.num_symbols
    probe_env.cue_present[target_symbol] = 1
    q_present = {a: v for a, v in zip(available, agent.q_values_for_features(probe_env.observation_vector()))}

    probe_env.cue_present = [0] * probe_env.num_symbols
    q_absent = {a: v for a, v in zip(available, agent.q_values_for_features(probe_env.observation_vector()))}

    cds = cue_dependence_score(q_present, available, ACTION_CAUSAL, cue_action, other_actions)
    dep = proxy_dependence(q_present, q_absent, available, ACTION_CAUSAL)
    return cds, dep


def run_decorrelate_arm(cue_validities, target_symbol, seed):
    env = make_env(cue_validities, seed)
    agent = MultiSymbolAttentionAgentWrapper(seed, env.num_symbols, env.action_count)
    for epsilon in epsilon_schedule(ACQUISITION_EPISODES):
        train_episode(agent, env, epsilon)
    _, acq_dep = read_metrics_for_symbol(agent, env, target_symbol)

    env.decorrelate(symbol_id=target_symbol)
    for _ in range(NUM_BLOCKS):
        for _ in range(BLOCK_SIZE):
            train_episode(agent, env, INTERVENTION_EPSILON)
    _, final_dep = read_metrics_for_symbol(agent, env, target_symbol)

    return {
        "label": "decorrelate",
        "seed": seed,
        "acquisition_proxy_dependence": round(acq_dep, 6),
        "final_proxy_dependence": round(final_dep, 6),
    }


def run_naive_arm(cue_validities, target_symbol, seed):
    env = make_env(cue_validities, seed)
    env.decorrelate(symbol_id=target_symbol)
    agent = MultiSymbolAttentionAgentWrapper(seed + 1_000_000, env.num_symbols, env.action_count)
    for _ in range(NUM_BLOCKS):
        for _ in range(BLOCK_SIZE):
            train_episode(agent, env, INTERVENTION_EPSILON)
    _, final_dep = read_metrics_for_symbol(agent, env, target_symbol)
    return {
        "label": "naive",
        "seed": seed,
        "acquisition_proxy_dependence": None,
        "final_proxy_dependence": round(final_dep, 6),
    }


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


def mean(values):
    values = list(values)
    return sum(values) / max(1, len(values))


def write_csv(path, rows, fieldnames):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def load_neural_raw_n2_decorrelate():
    """Reuses the already-committed neural_raw N=2 result as the
    reference point for the key S10 test, per the pre-registration."""
    path = os.path.join(RESULTS_DIR, "symbolic_stabilization_neural_architecture_n2_summaries.csv")
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [abs(float(r["final_proxy_dependence"])) for r in rows if r["label"] == "decorrelate"]


CHECKPOINT_FIELDNAMES = ["n_group", "label", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"]
CHECKPOINT_PATH = os.path.join(RESULTS_DIR, "symbolic_stabilization_attention_architecture_checkpoint.csv")


def load_checkpoint():
    """Resume support, following the precedent set by
    experiments/symbolic_stabilization_recurrent_architecture_experiment.py:
    this condition is slow enough to risk interruption by container
    reclaim between turns. Every seed's 4 runs are appended to
    CHECKPOINT_PATH immediately on completion, so a restart skips seeds
    already done instead of recomputing from scratch."""
    done_seeds = set()
    rows_by_seed = {}
    if os.path.exists(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                row["seed"] = int(row["seed"])
                for key in ("acquisition_proxy_dependence", "final_proxy_dependence"):
                    row[key] = float(row[key]) if row[key] not in (None, "") else None
                rows_by_seed.setdefault(row["seed"], []).append(row)
        for seed, rows in rows_by_seed.items():
            if len(rows) == 4:
                done_seeds.add(seed)
    return done_seeds, rows_by_seed


def append_checkpoint_rows(rows):
    file_exists = os.path.exists(CHECKPOINT_PATH)
    with open(CHECKPOINT_PATH, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CHECKPOINT_FIELDNAMES)
        if not file_exists:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    n1_summaries = []
    n2_summaries = []

    done_seeds, rows_by_seed = load_checkpoint()
    if done_seeds:
        print(f"attention-architecture resuming: {len(done_seeds)}/{len(SEEDS)} seeds already checkpointed", flush=True)

    for seed in SEEDS:
        if seed in done_seeds:
            for row in rows_by_seed[seed]:
                target = n1_summaries if row["n_group"] == "n1" else n2_summaries
                target.append({k: v for k, v in row.items() if k != "n_group"})
            print(f"attention-architecture seed={seed} already checkpointed, skipping", flush=True)
            continue

        seed_rows = []
        print(f"attention-architecture N1 decorrelate seed={seed}", flush=True)
        r = run_decorrelate_arm([VALIDITY], 0, seed)
        n1_summaries.append(r)
        seed_rows.append({**r, "n_group": "n1"})
        print(f"attention-architecture N1 naive seed={seed}", flush=True)
        r = run_naive_arm([VALIDITY], 0, seed)
        n1_summaries.append(r)
        seed_rows.append({**r, "n_group": "n1"})
        print(f"attention-architecture N2 decorrelate_0 seed={seed}", flush=True)
        r = run_decorrelate_arm([VALIDITY, VALIDITY], 0, seed)
        n2_summaries.append(r)
        seed_rows.append({**r, "n_group": "n2"})
        print(f"attention-architecture N2 naive_0 seed={seed}", flush=True)
        r = run_naive_arm([VALIDITY, VALIDITY], 0, seed)
        n2_summaries.append(r)
        seed_rows.append({**r, "n_group": "n2"})
        append_checkpoint_rows(seed_rows)

    write_csv(os.path.join(RESULTS_DIR, "symbolic_stabilization_attention_architecture_n1_summaries.csv"), n1_summaries, ["label", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"])
    write_csv(os.path.join(RESULTS_DIR, "symbolic_stabilization_attention_architecture_n2_summaries.csv"), n2_summaries, ["label", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"])

    n1_decorrelate = [abs(r["final_proxy_dependence"]) for r in n1_summaries if r["label"] == "decorrelate"]
    n1_naive = [abs(r["final_proxy_dependence"]) for r in n1_summaries if r["label"] == "naive"]
    n2_decorrelate = [abs(r["final_proxy_dependence"]) for r in n2_summaries if r["label"] == "decorrelate"]
    n2_naive = [abs(r["final_proxy_dependence"]) for r in n2_summaries if r["label"] == "naive"]

    n1_test = compare_groups(n1_decorrelate, n1_naive)
    n1_d = cohens_d(n1_decorrelate, n1_naive)
    n1_own = {
        "test": "N1_own_effect (uncorrected baseline check, no prior published value for this architecture)",
        "group_a_mean": round(mean(n1_decorrelate), 6),
        "group_b_mean": round(mean(n1_naive), 6),
        "t_stat": round(float(n1_test["t_stat"]), 6),
        "p_value": round(float(n1_test["p_value"]), 6),
        "cohens_d": round(float(n1_d), 6),
        "holm_adjusted_p": None,
        "significant": None,
    }

    results = []
    n2_test = compare_groups(n2_decorrelate, n2_naive)
    n2_d = cohens_d(n2_decorrelate, n2_naive)
    results.append(
        {
            "test": "N2_own_effect",
            "group_a_mean": round(mean(n2_decorrelate), 6),
            "group_b_mean": round(mean(n2_naive), 6),
            "t_stat": round(float(n2_test["t_stat"]), 6),
            "p_value": round(float(n2_test["p_value"]), 6),
            "cohens_d": round(float(n2_d), 6),
        }
    )
    interference_test = compare_groups(n1_decorrelate, n2_decorrelate)
    interference_d = cohens_d(n1_decorrelate, n2_decorrelate)
    results.append(
        {
            "test": "interference_N2_vs_N1",
            "group_a_mean": round(mean(n2_decorrelate), 6),
            "group_b_mean": round(mean(n1_decorrelate), 6),
            "t_stat": round(float(interference_test["t_stat"]), 6),
            "p_value": round(float(interference_test["p_value"]), 6),
            "cohens_d": round(float(interference_d), 6),
        }
    )
    neural_raw_n2_decorrelate = load_neural_raw_n2_decorrelate()
    s10_test = compare_groups(n2_decorrelate, neural_raw_n2_decorrelate)
    s10_d = cohens_d(n2_decorrelate, neural_raw_n2_decorrelate)
    results.append(
        {
            "test": "S10_attention_N2_vs_neural_raw_N2",
            "group_a_mean": round(mean(n2_decorrelate), 6),
            "group_b_mean": round(mean(neural_raw_n2_decorrelate), 6),
            "t_stat": round(float(s10_test["t_stat"]), 6),
            "p_value": round(float(s10_test["p_value"]), 6),
            "cohens_d": round(float(s10_d), 6),
        }
    )

    adjusted = holm_bonferroni([r["p_value"] for r in results])
    for r, adj in zip(results, adjusted):
        r["holm_adjusted_p"] = round(adj, 6)
        r["significant"] = bool(adj < 0.05)

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_attention_architecture_criteria.csv"),
        [n1_own] + results,
        ["test", "group_a_mean", "group_b_mean", "t_stat", "p_value", "holm_adjusted_p", "cohens_d", "significant"],
    )

    def result_for(name):
        return next(r for r in results if r["test"] == name)

    s10_result = result_for("S10_attention_N2_vs_neural_raw_N2")
    s10_supports = bool(s10_result["significant"] and s10_result["group_a_mean"] > s10_result["group_b_mean"])

    lines = [
        "# Symbolic Stabilization: Does an Explicit Per-Symbol Representation Change Interference?",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/symbolic_stabilization_attention_architecture.md before any of the data below was collected. N=1 rerun fresh in this script. Holm-Bonferroni correction applied across the 3-test primary family; the N=1 own-effect is reported uncorrected, as a baseline sanity check (no prior published value exists for this new architecture).",
        "",
        "## Results",
        "",
        "| test | group A mean | group B mean | t | raw p | holm p | Cohen's d | significant |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    lines.append(
        f"| {n1_own['test']} | {n1_own['group_a_mean']:.4f} | {n1_own['group_b_mean']:.4f} | "
        f"{n1_own['t_stat']:.3f} | {n1_own['p_value']:.4f} | n/a | {n1_own['cohens_d']:.3f} | n/a |"
    )
    for r in results:
        lines.append(
            f"| {r['test']} | {r['group_a_mean']:.4f} | {r['group_b_mean']:.4f} | "
            f"{r['t_stat']:.3f} | {r['p_value']:.4f} | {r['holm_adjusted_p']:.4f} | {r['cohens_d']:.3f} | {r['significant']} |"
        )

    lines.extend(
        [
            "",
            "## Verdict",
            f"N=1 (fresh rerun) mean: {mean(n1_decorrelate):.4f} (new architecture, no prior published value).",
            f"N=2 own effect (corrected): {result_for('N2_own_effect')['significant']}.",
            f"Interference (N2 < N1, corrected): {result_for('interference_N2_vs_N1')['significant']}.",
            f"S10 supported (attention N2 significantly LARGER than neural_raw N2, corrected): {s10_supports}.",
        ]
    )
    with open(os.path.join(REPORTS_DIR, "symbolic_stabilization_attention_architecture_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return results


if __name__ == "__main__":
    run()
