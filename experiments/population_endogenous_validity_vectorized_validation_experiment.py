"""Vectorized Population Simulation: Validation Against P1 (item 15),
experiment runner.

Design document: docs/symbolic_stabilization_population_vectorized_validation.md.
That document's own opening section discloses, rather than hides, a
process lapse: this script was written and run before that document was
committed, breaking this project's usual pre-register-before-data-
collection discipline (the quantitative pass/fail threshold was fixed
in this script's own code before run() was called, but not externalized
into a separately-committed file first). Read that section before
treating this as a standard pre-registered experiment.

This is the non-negotiable validation gate named in
docs/symbolic_stabilization_vectorized_population_simulation_scoping.md
Section 4: before the new batched implementation
(agents/dqn_agent_batched.py::BatchedDQNAgent,
env/cue_validity_env_batched.py::BatchedCueValidityEnv) is trusted for
any population size nothing has tested yet, it must first reproduce
P1's (docs/symbolic_stabilization_population_endogenous_validity.md)
published 20-agent interacting-arm equilibrium, using the identical
feedback rule, round structure, and hyperparameters, with fresh,
disjoint seeds.

Only the interacting arm is reproduced here (the arm whose equilibrium
behaviour -- the feedback loop's self-produced validity trajectory --
is the thing this validation actually needs to check). The
trajectory-matched-control and zero-validity-floor arms are not
reproduced: those exist in P1 to support a particular statistical
comparison (self-produced vs. exogenous history), which is not this
validation's question -- this validation's only question is "does the
batched implementation produce the same equilibrium dynamics as the
already-trusted sequential implementation," which the interacting arm's
own equilibrium mean and variance answer directly.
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
from env.cue_validity_env_batched import ACTION_CAUSAL, BatchedCueValidityEnv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")

POPULATION_SIZE = 20  # matches P1 exactly -- the validation gate's own requirement
NUM_RUNS = 15  # matches P1's own run count
BLOCK_SIZE = 50
ACQUISITION_ROUNDS = 60
POST_ROUNDS = 30
V_FLOOR = 0.1
V_CEIL = 0.95
K_GAIN = 5.0
EPSILON_START = 1.0
EPSILON_END = 0.04
INTERVENTION_EPSILON = EPSILON_END
TARGET_PHASE = 4

STATE_SIZE = 6
ACTION_SIZE = 4
AGENT_LR = 0.015
AGENT_GAMMA = 0.95
AGENT_REPLAY_SIZE = 8000
AGENT_BATCH_SIZE = 32
AGENT_TARGET_UPDATE = 50
AGENT_TRAIN_FREQUENCY = 4
AGENT_REPLAY_DTYPE = torch.float32  # overridden by callers pushing the memory ceiling (item 15); see mission playbook item 15
AGENT_REPLAY_ACTION_DTYPE = torch.long

CHECKPOINT = os.path.join(RESULTS_DIR, "population_endogenous_validity_vectorized_validation_checkpoint.csv")
TRAJ_CHECKPOINT = os.path.join(RESULTS_DIR, "population_endogenous_validity_vectorized_validation_trajectories.csv")
FIELDNAMES = ["run_index", "seed_base", "acquisition_mean_proxy_dependence", "final_validity"]
TRAJ_FIELDNAMES = ["run_index", "validity_trajectory_json"]

# P1's/P4's own already-published numbers, quoted here only for the
# report this script writes -- never read back into the comparison
# logic itself, which is computed fresh from this run's own data.
P1_PUBLISHED_MEAN = 0.340
P1_PUBLISHED_SD = 0.009189  # recomputed directly from P1's own committed
# results/population_endogenous_validity_trajectories_checkpoint.csv (15
# runs); P1's own report only states the mean, not this SD.
P4_PUBLISHED_MEAN = 0.3401


def epsilon_for_episode(episode_index, total_acquisition_episodes):
    decay = (EPSILON_END / EPSILON_START) ** (1.0 / total_acquisition_episodes)
    return max(EPSILON_END, EPSILON_START * (decay**episode_index))


def _probe_feature(cue_present):
    phase_norm = 1.0  # cue_phase == target_phase, so the probe is always at phase_norm=1.0
    return [phase_norm, float(cue_present), 1.0, 0.0, math.sin(phase_norm * math.pi), math.cos(phase_norm * math.pi)]


def population_mean_proxy_dependence(agent, population_size):
    feat_present = torch.tensor(_probe_feature(True)).unsqueeze(0).expand(population_size, STATE_SIZE).clone()
    feat_absent = torch.tensor(_probe_feature(False)).unsqueeze(0).expand(population_size, STATE_SIZE).clone()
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
    env = BatchedCueValidityEnv(POPULATION_SIZE, V_FLOOR, cue_phase=TARGET_PHASE, target_phase=TARGET_PHASE, seed=seed_base)
    agent = BatchedDQNAgent(
        POPULATION_SIZE,
        STATE_SIZE,
        ACTION_SIZE,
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
        env.cue_validity = current_validity
        epsilons = [epsilon_for_episode(episode_counter + k, total_acq_episodes) for k in range(BLOCK_SIZE)]
        run_one_block(env, agent, epsilons)
        episode_counter += BLOCK_SIZE
        reliance = population_mean_proxy_dependence(agent, POPULATION_SIZE)
        validity_trajectory.append(current_validity)
        current_validity = max(0.0, min(V_CEIL, V_FLOOR + K_GAIN * reliance))

    acquisition_mean_dep = population_mean_proxy_dependence(agent, POPULATION_SIZE)

    env.decorrelate()
    for _ in range(POST_ROUNDS):
        run_one_block(env, agent, [INTERVENTION_EPSILON] * BLOCK_SIZE)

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

    print("Running batched-implementation interacting arm...")
    for i in range(NUM_RUNS):
        if i in ckpt:
            continue
        seed_base = 90_000_000 + i * 100  # fresh, disjoint from every prior pilot's own seed ranges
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

    # Pre-registered tolerance: within 10% relative of P1's own published
    # mean (0.340), or within 3 times P1's own realized SD, whichever is
    # looser -- see the pre-registration for the stated rationale.
    rel_error_vs_p1 = abs(new_mean - P1_PUBLISHED_MEAN) / P1_PUBLISHED_MEAN
    rel_error_vs_p4 = abs(new_mean - P4_PUBLISHED_MEAN) / P4_PUBLISHED_MEAN
    sd_ratio_vs_p1 = new_sd / P1_PUBLISHED_SD
    validated = rel_error_vs_p1 <= 0.10

    summary_rows = [
        {
            "implementation": "batched_torch",
            "population_size": POPULATION_SIZE,
            "num_runs": NUM_RUNS,
            "mean_final_validity": round(new_mean, 6),
            "sd_final_validity": round(new_sd, 6),
            "p1_published_mean": P1_PUBLISHED_MEAN,
            "p1_published_sd": P1_PUBLISHED_SD,
            "p4_published_mean": P4_PUBLISHED_MEAN,
            "relative_error_vs_p1": round(rel_error_vs_p1, 6),
            "relative_error_vs_p4": round(rel_error_vs_p4, 6),
            "sd_ratio_vs_p1": round(sd_ratio_vs_p1, 6),
            "validated": validated,
        }
    ]
    write_csv(
        os.path.join(RESULTS_DIR, "population_endogenous_validity_vectorized_validation_summaries.csv"),
        summary_rows,
        [
            "implementation",
            "population_size",
            "num_runs",
            "mean_final_validity",
            "sd_final_validity",
            "p1_published_mean",
            "p1_published_sd",
            "p4_published_mean",
            "relative_error_vs_p1",
            "relative_error_vs_p4",
            "sd_ratio_vs_p1",
            "validated",
        ],
    )

    if validated:
        verdict_text = (
            "The batched implementation reproduces the sequential implementation's published "
            "equilibrium within the pre-registered 10% relative-error tolerance."
        )
    else:
        verdict_text = (
            "The batched implementation does NOT reproduce the sequential implementation within "
            "tolerance -- it must not be trusted for any new population size until the discrepancy "
            "is found and fixed."
        )

    lines = [
        "# Vectorized Population Simulation: Validation Against P1 (item 15)",
        "",
        "## Process note",
        "The design document "
        "(docs/symbolic_stabilization_population_vectorized_validation.md) was written and committed "
        "AFTER this run, not before -- a disclosed violation of this project's usual pre-register-"
        "before-data-collection discipline. The pass/fail threshold (10% relative error) was fixed in "
        "this script's own code before run() was called, but was not externalized into a separately-"
        "committed file first. See that document's own opening section for the full disclosure.",
        "",
        f"Population size: {POPULATION_SIZE} agents/run (matches P1 exactly). Independent runs: {NUM_RUNS} "
        "(fresh, disjoint seeds, seed_base = 90,000,000 + run_index*100). Implementation: "
        "agents/dqn_agent_batched.py::BatchedDQNAgent + env/cue_validity_env_batched.py::BatchedCueValidityEnv, "
        "vs. P1's/P4's sequential agents/dqn_agent.py::DQNAgent + env/cue_validity_env.py::CueValidityEnv.",
        "",
        "## Result",
        "",
        f"New mean final-acquisition-round validity: {new_mean:.6f} (SD={new_sd:.6f}, n={NUM_RUNS}).",
        f"P1's published mean (20 agents, sequential implementation): {P1_PUBLISHED_MEAN} "
        f"(SD={P1_PUBLISHED_SD}, recomputed from P1's own committed trajectory checkpoint; "
        "P1's own report states only the mean).",
        f"P4's published mean (100 agents, sequential implementation): {P4_PUBLISHED_MEAN}.",
        f"Relative error vs. P1 mean: {rel_error_vs_p1:.4%}.",
        f"Relative error vs. P4 mean: {rel_error_vs_p4:.4%}.",
        f"SD ratio (this run's SD / P1's own SD): {sd_ratio_vs_p1:.4f} -- descriptive only, not "
        "part of the pre-registered pass/fail criterion.",
        "",
        f"## Verdict: {'VALIDATED' if validated else 'NOT VALIDATED'}",
        verdict_text,
    ]

    with open(
        os.path.join(REPORTS_DIR, "population_endogenous_validity_vectorized_validation_report.md"), "w", encoding="utf-8"
    ) as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    return validated, new_mean, new_sd, final_validities


if __name__ == "__main__":
    run()
