"""Vectorized Population Simulation: Validation Against P2 (item 15),
experiment runner.

Design document: docs/symbolic_stabilization_population_multisymbol_vectorized_validation.md,
written and committed before any data for this run was collected --
correcting the disclosed process lapse from the single-symbol
validation run (docs/symbolic_stabilization_population_vectorized_validation.md).

The non-negotiable validation gate for the multi-symbol lineage (P2,
P3, P5, P6): before
env/multi_symbol_cue_validity_env_batched.py::BatchedMultiSymbolCueValidityEnv
is trusted for any population size nothing has tested yet, it must
first reproduce P2's own published 20-agent, 2-symbol
`interacting_n2_real` equilibrium, using the identical feedback rule,
round structure, and hyperparameters, with fresh, disjoint seeds.
BatchedDQNAgent itself is reused unchanged from the single-symbol
validation (its state_size/action_size are already generic).

Only the feedback-loop acquisition phase is reproduced (matching the
single-symbol validation's own scope) -- not P2's full post-
decorrelation-intervention design, which is not this validation's
question.
"""

import csv
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from agents.dqn_agent_batched import BatchedDQNAgent
from env.multi_symbol_cue_validity_env_batched import ACTION_CAUSAL, BatchedMultiSymbolCueValidityEnv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")

POPULATION_SIZE = 20  # matches P2 exactly -- the validation gate's own requirement
NUM_RUNS = 15  # matches P2's own run count
BLOCK_SIZE = 50
ACQUISITION_ROUNDS = 60
V_FLOOR = 0.1
V_CEIL = 0.95
K_GAIN = 5.0
EPSILON_START = 1.0
EPSILON_END = 0.04
TARGET_PHASE = 4

TARGET_SYMBOL = 0
COMPANION_SYMBOL = 1

AGENT_LR = 0.015
AGENT_GAMMA = 0.95
AGENT_REPLAY_SIZE = 8000
AGENT_BATCH_SIZE = 32
AGENT_TARGET_UPDATE = 50
AGENT_TRAIN_FREQUENCY = 4
AGENT_REPLAY_DTYPE = torch.float32  # overridden by callers pushing the memory ceiling (item 15); see mission playbook item 15
AGENT_REPLAY_ACTION_DTYPE = torch.long

CHECKPOINT = os.path.join(RESULTS_DIR, "population_multisymbol_endogenous_validity_vectorized_validation_checkpoint.csv")
TRAJ_CHECKPOINT = os.path.join(RESULTS_DIR, "population_multisymbol_endogenous_validity_vectorized_validation_trajectories.csv")
FIELDNAMES = ["run_index", "seed_base", "acquisition_mean_proxy_dependence", "final_validity"]
TRAJ_FIELDNAMES = ["run_index", "validity_trajectory_json"]

# P2's own already-published number, recomputed directly from its own
# committed results/population_multisymbol_endogenous_validity_trajectories_checkpoint.csv
# (interacting_n2_real arm, n=15), quoted here only for the report this
# script writes -- never read back into the comparison logic itself,
# which is computed fresh from this run's own data.
P2_PUBLISHED_MEAN = 0.162097
P2_PUBLISHED_SD = 0.003138


def epsilon_for_episode(episode_index, total_acquisition_episodes):
    decay = (EPSILON_END / EPSILON_START) ** (1.0 / total_acquisition_episodes)
    return max(EPSILON_END, EPSILON_START * (decay**episode_index))


def _probe_feature(num_symbols, target_symbol, target_present):
    phase_norm = 1.0  # cue_phase == target_phase, so the probe is always at phase_norm=1.0
    cue_bits = [0.0] * num_symbols
    cue_bits[target_symbol] = float(target_present)
    return [phase_norm] + cue_bits + [1.0, 0.0, math.sin(phase_norm * math.pi), math.cos(phase_norm * math.pi)]


def population_mean_proxy_dependence(agent, population_size, num_symbols, target_symbol):
    feature_dim = num_symbols + 5
    feat_present = (
        torch.tensor(_probe_feature(num_symbols, target_symbol, True)).unsqueeze(0).expand(population_size, feature_dim).clone()
    )
    feat_absent = (
        torch.tensor(_probe_feature(num_symbols, target_symbol, False)).unsqueeze(0).expand(population_size, feature_dim).clone()
    )
    q_present = agent.q_values(feat_present)
    q_absent = agent.q_values(feat_absent)
    causal_rate_present = torch.softmax(q_present, dim=-1)[:, ACTION_CAUSAL]
    causal_rate_absent = torch.softmax(q_absent, dim=-1)[:, ACTION_CAUSAL]
    return (causal_rate_present - causal_rate_absent).mean().item()


def run_one_block(env, agent, epsilons):
    for epsilon in epsilons:
        state = env.reset()
        done = torch.zeros(env.population_size, dtype=torch.bool)
        while not done.all():
            action = agent.act(state, epsilon)
            next_state, reward, done, _info = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            agent.train_step()
            state = next_state


def run_interacting(seed_base):
    env = BatchedMultiSymbolCueValidityEnv(
        POPULATION_SIZE, [V_FLOOR, V_CEIL], cue_phase=TARGET_PHASE, target_phase=TARGET_PHASE, seed=seed_base
    )
    agent = BatchedDQNAgent(
        POPULATION_SIZE,
        env.feature_dim,
        env.action_count,
        seed=seed_base,
        lr=AGENT_LR,
        gamma=AGENT_GAMMA,
        replay_size=AGENT_REPLAY_SIZE,
        batch_size=AGENT_BATCH_SIZE,
        target_update=AGENT_TARGET_UPDATE,
        train_frequency=AGENT_TRAIN_FREQUENCY,
        replay_dtype=AGENT_REPLAY_DTYPE,
        replay_action_dtype=AGENT_REPLAY_ACTION_DTYPE,
    )

    validity_trajectory = []
    current_validity = V_FLOOR
    total_acq_episodes = ACQUISITION_ROUNDS * BLOCK_SIZE
    episode_counter = 0
    for _ in range(ACQUISITION_ROUNDS):
        env.cue_validities[TARGET_SYMBOL] = current_validity
        epsilons = [epsilon_for_episode(episode_counter + k, total_acq_episodes) for k in range(BLOCK_SIZE)]
        run_one_block(env, agent, epsilons)
        episode_counter += BLOCK_SIZE
        reliance = population_mean_proxy_dependence(agent, POPULATION_SIZE, env.num_symbols, TARGET_SYMBOL)
        validity_trajectory.append(current_validity)
        current_validity = max(0.0, min(V_CEIL, V_FLOOR + K_GAIN * reliance))

    acquisition_mean_dep = population_mean_proxy_dependence(agent, POPULATION_SIZE, env.num_symbols, TARGET_SYMBOL)

    return validity_trajectory, acquisition_mean_dep


def load_checkpoint():
    if not os.path.exists(CHECKPOINT):
        return {}
    with open(CHECKPOINT, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {int(r["run_index"]): r for r in rows}


def append_checkpoint(row):
    exists = os.path.exists(CHECKPOINT)
    with open(CHECKPOINT, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def append_traj_checkpoint(run_index, trajectory):
    exists = os.path.exists(TRAJ_CHECKPOINT)
    with open(TRAJ_CHECKPOINT, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TRAJ_FIELDNAMES)
        if not exists:
            writer.writeheader()
        writer.writerow({"run_index": run_index, "validity_trajectory_json": json.dumps(trajectory)})


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    ckpt = load_checkpoint()

    print("Running batched-implementation multi-symbol interacting arm...")
    for i in range(NUM_RUNS):
        if i in ckpt:
            continue
        seed_base = 91_000_000 + i * 100  # fresh, disjoint from every prior pilot's own seed ranges
        trajectory, acq_dep = run_interacting(seed_base)
        append_traj_checkpoint(i, trajectory)
        row = {
            "run_index": i,
            "seed_base": seed_base,
            "acquisition_mean_proxy_dependence": round(acq_dep, 6),
            "final_validity": round(trajectory[-1], 6),
        }
        append_checkpoint(row)
        ckpt[i] = row
        print(f"  run {i}: acq_dep={acq_dep:.4f} final_validity={trajectory[-1]:.4f}")

    final_validities = [float(ckpt[i]["final_validity"]) for i in range(NUM_RUNS)]
    new_mean = statistics.mean(final_validities)
    new_sd = statistics.stdev(final_validities) if len(final_validities) > 1 else 0.0

    rel_error_vs_p2 = abs(new_mean - P2_PUBLISHED_MEAN) / P2_PUBLISHED_MEAN
    sd_ratio_vs_p2 = new_sd / P2_PUBLISHED_SD if P2_PUBLISHED_SD > 0 else float("nan")
    validated = rel_error_vs_p2 <= 0.10

    summary_rows = [
        {
            "implementation": "batched_torch",
            "population_size": POPULATION_SIZE,
            "num_symbols": 2,
            "num_runs": NUM_RUNS,
            "mean_final_validity": round(new_mean, 6),
            "sd_final_validity": round(new_sd, 6),
            "p2_published_mean": P2_PUBLISHED_MEAN,
            "p2_published_sd": P2_PUBLISHED_SD,
            "relative_error_vs_p2": round(rel_error_vs_p2, 6),
            "sd_ratio_vs_p2": round(sd_ratio_vs_p2, 6),
            "validated": validated,
        }
    ]
    write_csv(
        os.path.join(RESULTS_DIR, "population_multisymbol_endogenous_validity_vectorized_validation_summaries.csv"),
        summary_rows,
        [
            "implementation",
            "population_size",
            "num_symbols",
            "num_runs",
            "mean_final_validity",
            "sd_final_validity",
            "p2_published_mean",
            "p2_published_sd",
            "relative_error_vs_p2",
            "sd_ratio_vs_p2",
            "validated",
        ],
    )

    if validated:
        verdict_text = "VALIDATED"
    else:
        verdict_text = "NOT VALIDATED -- do not trust the multi-symbol batched implementation until this is investigated"

    lines = [
        "# Vectorized Population Simulation: Validation Against P2 (item 15)",
        "",
        "## Pre-registration",
        "Design, pass/fail criterion (10% relative error vs. P2's published mean),"
        " and the P2 reference values were written and committed in"
        " docs/symbolic_stabilization_population_multisymbol_vectorized_validation.md"
        " before any of the data below was collected.",
        "",
        "## Result",
        f"New mean final-acquisition-round validity (target symbol): {new_mean:.6f} (SD={new_sd:.6f}, n={NUM_RUNS}).",
        f"P2's own mean (N=20, 2 symbols, sequential): {P2_PUBLISHED_MEAN:.6f}.",
        f"Relative error vs. P2 mean: {rel_error_vs_p2 * 100:.4f}%.",
        f"SD ratio (this run's SD / P2's own SD): {sd_ratio_vs_p2:.4f}.",
        "",
        f"**Verdict: {verdict_text}**",
    ]

    with open(
        os.path.join(REPORTS_DIR, "population_multisymbol_endogenous_validity_vectorized_validation_report.md"),
        "w",
        encoding="utf-8",
    ) as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    return validated, new_mean, new_sd, final_validities


if __name__ == "__main__":
    run()
