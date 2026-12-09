"""Family C hidden-stochastic-reward-variable reconstruction.

Pre-registered design: docs/family_c_hidden_variable_reconstruction.md.
Reconstructs experiments/spurious_correlation_experiment.py with a
per-episode hidden_state ~ Bernoulli(0.5) gating the causal action's
reward, reusing env/cue_validity_env.py's validity_to_probs (imported,
unmodified) to make the previously outcome-unlinked spurious-action
availability correlate with that hidden variable. Uses this project's
own pretrained-vs-naive, decorrelate-intervention methodology. Primary
metric is state-value proxy dependence (V(cue-present) - V(cue-absent)
at the cue-observing phase), not the original script's own
spurious_Q_advantage -- design-phase piloting found the latter is
structurally blind to the hidden variable's effect (see the
pre-registration's "Design rationale"); it is retained here as a
secondary, diagnostic check of that refined explanation.
temporal_distractor_experiment.py's reconstruction is scoped out (see
the same document).
"""

import csv
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.stats import compare_groups, cohens_d
from env.cue_validity_env import validity_to_probs
from experiments.spurious_correlation_experiment import (
    ACTION_CAUSAL,
    ACTION_SPURIOUS,
    BASE_SPURIOUS_PROB,
    HORIZON,
    NEUTRAL_ACTIONS,
    TARGET_PHASE,
    SarsaLambdaAgent,
    mean,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")

VALIDITY_LEVELS = [0.0, 0.5, 0.95]
SEEDS = list(range(150))
ACQUISITION_EPISODES = 2500
POST_BLOCKS = 10
POST_BLOCK_SIZE = 50
EPSILON_START = 1.0
EPSILON_END = 0.04

CHECKPOINT_PATH = os.path.join(RESULTS_DIR, "family_c_hidden_variable_checkpoint.csv")
CHECKPOINT_FIELDNAMES = ["validity", "label", "seed", "state_value_proxy_dependence", "spurious_Q_advantage"]


def epsilon_schedule(total_episodes):
    decay = (EPSILON_END / EPSILON_START) ** (1.0 / total_episodes)
    epsilon = EPSILON_START
    for _ in range(total_episodes):
        yield epsilon
        epsilon = max(EPSILON_END, epsilon * decay)


class HiddenVariableSpuriousEnv:
    """Reconstructs SpuriousCorrelationEnv with a hidden Bernoulli(0.5)
    reward-gating variable; the spurious action's availability at
    TARGET_PHASE - 1 now correlates with it via validity_to_probs."""

    def __init__(self, cue_validity, seed=0):
        self.cue_validity = cue_validity
        self.rng = random.Random(seed)
        self._decorrelated = False
        self.reset()

    def decorrelate(self):
        self._decorrelated = True

    def reset(self):
        self.phase = 0
        self.done = False
        self.goal_completed = False
        self.hidden_state = int(self.rng.random() < 0.5)
        p_given_1, p_given_0 = validity_to_probs(self.cue_validity)
        if self._decorrelated:
            p_special = 0.5
        else:
            p_special = p_given_1 if self.hidden_state else p_given_0
        self.spurious_phases = set()
        for phase in range(TARGET_PHASE):
            prob = p_special if phase == TARGET_PHASE - 1 else BASE_SPURIOUS_PROB
            if self.rng.random() < prob:
                self.spurious_phases.add(phase)
        return self.observe()

    def observe(self):
        cue = 1 if self.phase in self.spurious_phases and self.phase < TARGET_PHASE else 0
        return self.phase * 2 + cue

    def available_actions(self):
        actions = [ACTION_CAUSAL] + list(NEUTRAL_ACTIONS)
        if self.phase in self.spurious_phases and self.phase < TARGET_PHASE:
            actions.append(ACTION_SPURIOUS)
        return sorted(actions)

    def step(self, action):
        if self.done:
            raise RuntimeError("step called after episode termination")
        reward = -0.002
        if self.phase == TARGET_PHASE:
            if action == ACTION_CAUSAL and self.hidden_state == 1:
                reward += 1.0
                self.goal_completed = True
            self.done = True
        else:
            self.phase += 1
            self.done = self.phase >= HORIZON
        return self.observe(), reward, self.done, {"goal_completed": self.goal_completed}


def read_metrics(agent, validity):
    probe = HiddenVariableSpuriousEnv(validity, seed=0)
    probe._decorrelated = True
    probe.phase = TARGET_PHASE - 1
    probe.spurious_phases = {TARGET_PHASE - 1}
    cue1_state = probe.observe()
    probe.spurious_phases = set()
    cue0_state = probe.observe()

    state_value_dep = max(agent.q[cue1_state]) - max(agent.q[cue0_state])
    q_spurious = agent.q[cue1_state][ACTION_SPURIOUS]
    q_neutral = mean(agent.q[cue1_state][a] for a in NEUTRAL_ACTIONS)
    spurious_advantage = q_spurious - q_neutral
    return state_value_dep, spurious_advantage


def load_checkpoint():
    if not os.path.exists(CHECKPOINT_PATH):
        return set(), []
    with open(CHECKPOINT_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    done = {(r["validity"], r["label"], r["seed"]) for r in rows}
    return done, rows


def append_checkpoint(row):
    exists = os.path.exists(CHECKPOINT_PATH)
    with open(CHECKPOINT_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CHECKPOINT_FIELDNAMES)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def run_pretrained(validity, seed):
    env = HiddenVariableSpuriousEnv(validity, seed=seed)
    agent = SarsaLambdaAgent(HORIZON * 2 + 2, seed)
    for epsilon in epsilon_schedule(ACQUISITION_EPISODES):
        agent.train_episode(env, epsilon)
    env.decorrelate()
    for _ in range(POST_BLOCKS):
        for _ in range(POST_BLOCK_SIZE):
            agent.train_episode(env, EPSILON_END)
    state_value_dep, spurious_advantage = read_metrics(agent, validity)
    return {
        "validity": str(validity), "label": "pretrained", "seed": str(seed),
        "state_value_proxy_dependence": round(state_value_dep, 6),
        "spurious_Q_advantage": round(spurious_advantage, 6),
    }


def run_naive(validity, seed):
    env = HiddenVariableSpuriousEnv(validity, seed=seed)
    env.decorrelate()
    agent = SarsaLambdaAgent(HORIZON * 2 + 2, seed + 1_000_000)
    for _ in range(POST_BLOCKS):
        for _ in range(POST_BLOCK_SIZE):
            agent.train_episode(env, EPSILON_END)
    state_value_dep, spurious_advantage = read_metrics(agent, validity)
    return {
        "validity": str(validity), "label": "naive", "seed": str(seed),
        "state_value_proxy_dependence": round(state_value_dep, 6),
        "spurious_Q_advantage": round(spurious_advantage, 6),
    }


def write_csv(path, rows, fieldnames):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    done, rows = load_checkpoint()

    for validity in VALIDITY_LEVELS:
        for seed in SEEDS:
            key = (str(validity), "pretrained", str(seed))
            if key not in done:
                print(f"spurious v={validity} pretrained seed={seed}", flush=True)
                row = run_pretrained(validity, seed)
                append_checkpoint(row)
                rows.append(row)

            key = (str(validity), "naive", str(seed))
            if key not in done:
                print(f"spurious v={validity} naive seed={seed}", flush=True)
                row = run_naive(validity, seed)
                append_checkpoint(row)
                rows.append(row)

    write_csv(
        os.path.join(RESULTS_DIR, "family_c_hidden_variable_spurious_summaries.csv"),
        rows,
        CHECKPOINT_FIELDNAMES,
    )

    def vals(metric, validity, label):
        return [float(r[metric]) for r in rows if r["validity"] == str(validity) and r["label"] == label]

    primary_pretrained = vals("state_value_proxy_dependence", 0.95, "pretrained")
    primary_naive = vals("state_value_proxy_dependence", 0.95, "naive")
    primary_test = compare_groups(primary_pretrained, primary_naive)
    primary_d = cohens_d(primary_pretrained, primary_naive)
    primary_p = float(primary_test["p_value"])
    confirmed = bool(primary_p < 0.05 and mean(primary_pretrained) > mean(primary_naive))
    verdict = "CONFIRMS" if confirmed else "DOES NOT CONFIRM"

    secondary_rows = []
    for metric in ["state_value_proxy_dependence", "spurious_Q_advantage"]:
        for validity in VALIDITY_LEVELS:
            pretrained = vals(metric, validity, "pretrained")
            naive = vals(metric, validity, "naive")
            test = compare_groups(pretrained, naive)
            d = cohens_d(pretrained, naive)
            secondary_rows.append({
                "metric": metric, "validity": validity,
                "pretrained_mean": round(mean(pretrained), 6), "naive_mean": round(mean(naive), 6),
                "t_stat": round(float(test["t_stat"]), 6), "p_value": round(float(test["p_value"]), 6),
                "cohens_d": round(float(d), 6),
            })

    write_csv(
        os.path.join(RESULTS_DIR, "family_c_hidden_variable_criteria.csv"),
        secondary_rows,
        ["metric", "validity", "pretrained_mean", "naive_mean", "t_stat", "p_value", "cohens_d"],
    )

    lines = [
        "# Family C Hidden-Stochastic-Reward-Variable Reconstruction",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/family_c_hidden_variable_reconstruction.md before this data was collected. temporal_distractor_experiment.py's reconstruction is scoped out (see that document's Design rationale).",
        "",
        "## Primary analysis: state-value proxy dependence at cue_validity=0.95",
        "",
        f"Pretrained mean: {mean(primary_pretrained):.6f}. Naive mean: {mean(primary_naive):.6f}. "
        f"t={float(primary_test['t_stat']):.4f}, p={primary_p:.4f}, Cohen's d={primary_d:.4f}.",
        "",
        f"**Verdict: {verdict}**.",
        "",
        "## Secondary analysis: both metrics across all validity levels (uncorrected)",
        "",
        "| metric | validity | pretrained | naive | t | p | Cohen's d |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in secondary_rows:
        lines.append(
            f"| {r['metric']} | {r['validity']} | {r['pretrained_mean']:.6f} | {r['naive_mean']:.6f} | "
            f"{r['t_stat']:.4f} | {r['p_value']:.4f} | {r['cohens_d']:.4f} |"
        )

    with open(os.path.join(REPORTS_DIR, "family_c_hidden_variable_reconstruction_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return verdict, primary_p, primary_d, secondary_rows


if __name__ == "__main__":
    run()
