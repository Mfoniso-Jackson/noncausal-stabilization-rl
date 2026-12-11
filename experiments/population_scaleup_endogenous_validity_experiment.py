"""Population-Scale Endogenous Validity: 5x Population-Size Scale-Up (P4),
experiment runner.

Pre-registered design: docs/symbolic_stabilization_population_scaleup_endogenous_validity.md.

No new environment or mechanism: reuses env/cue_validity_env.py::CueValidityEnv,
the same round-based training loop, feedback function, trajectory-matched
naive control, and run-level statistics as
experiments/population_endogenous_validity_experiment.py (P1). Written as
a standalone script with POPULATION_SIZE changed, rather than modifying
P1's own closed, already-published script, per this project's standing
convention of never retroactively editing a closed experiment's runner.
"""

import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.stats import cohens_d, compare_groups
from experiments.cue_validity_proxy_dependence_experiment import (
    EPSILON_END,
    EPSILON_START,
    TARGET_PHASE,
    LinearAgentWrapper,
    mean,
    read_metrics,
)
from env.cue_validity_env import CueValidityEnv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")

AGENT_TYPE = "linear_raw"
POPULATION_SIZE = 100  # P1's 20 x 5 -- the one variable this pilot changes
NUM_RUNS = 15
BLOCK_SIZE = 50
ACQUISITION_ROUNDS = 60
POST_ROUNDS = 30
V_FLOOR = 0.1
V_CEIL = 0.95
K_GAIN = 5.0
INTERVENTION_EPSILON = EPSILON_END

P1_PUBLISHED_EQUILIBRIUM_MEAN = 0.340  # from docs/symbolic_stabilization_report.md Future Research item 8

SEED_BASE_INTERACTING = 10_000_000
SEED_BASE_CONTROL = 11_000_000
SEED_BASE_FLOOR = 12_000_000

RUNS_CHECKPOINT = os.path.join(RESULTS_DIR, "population_scaleup_endogenous_validity_checkpoint.csv")
TRAJ_CHECKPOINT = os.path.join(RESULTS_DIR, "population_scaleup_endogenous_validity_trajectories_checkpoint.csv")
RUN_FIELDNAMES = ["arm", "run_index", "seed_base", "acquisition_mean_proxy_dependence", "final_post_mean_proxy_dependence"]
TRAJ_FIELDNAMES = ["run_index", "validity_trajectory_json"]


def epsilon_for_episode(episode_index, total_acquisition_episodes):
    decay = (EPSILON_END / EPSILON_START) ** (1.0 / total_acquisition_episodes)
    return max(EPSILON_END, EPSILON_START * (decay ** episode_index))


def make_population(seed_base, validity, n=POPULATION_SIZE):
    envs = [CueValidityEnv(validity, cue_phase=TARGET_PHASE, target_phase=TARGET_PHASE, seed=seed_base + j) for j in range(n)]
    agents = [LinearAgentWrapper(seed_base + j, orthogonal=False) for j in range(n)]
    return envs, agents


def train_round(envs, agents, epsilons):
    for env, agent in zip(envs, agents):
        for epsilon in epsilons:
            agent.train_episode(env, epsilon)


def population_mean_proxy_dependence(agents, validity):
    deps = [read_metrics(AGENT_TYPE, agent, validity)[1] for agent in agents]
    return mean(deps)


def run_interacting(seed_base):
    envs, agents = make_population(seed_base, V_FLOOR)
    validity_trajectory = []
    current_validity = V_FLOOR
    total_acq_episodes = ACQUISITION_ROUNDS * BLOCK_SIZE
    episode_counter = 0
    for _ in range(ACQUISITION_ROUNDS):
        for env in envs:
            env.cue_validity = current_validity
        epsilons = [epsilon_for_episode(episode_counter + k, total_acq_episodes) for k in range(BLOCK_SIZE)]
        train_round(envs, agents, epsilons)
        episode_counter += BLOCK_SIZE
        reliance = population_mean_proxy_dependence(agents, current_validity)
        validity_trajectory.append(current_validity)
        current_validity = max(0.0, min(V_CEIL, V_FLOOR + K_GAIN * reliance))

    acquisition_mean_dep = population_mean_proxy_dependence(agents, validity_trajectory[-1])

    for env in envs:
        env.decorrelate()
    for _ in range(POST_ROUNDS):
        train_round(envs, agents, [INTERVENTION_EPSILON] * BLOCK_SIZE)
    final_post_dep = population_mean_proxy_dependence(agents, 0.0)

    return validity_trajectory, acquisition_mean_dep, final_post_dep


def run_trajectory_matched_control(seed_base, validity_trajectory):
    envs, agents = make_population(seed_base, validity_trajectory[0])
    episode_counter = 0
    total_acq_episodes = ACQUISITION_ROUNDS * BLOCK_SIZE
    for round_validity in validity_trajectory:
        for env in envs:
            env.cue_validity = round_validity
        epsilons = [epsilon_for_episode(episode_counter + k, total_acq_episodes) for k in range(BLOCK_SIZE)]
        train_round(envs, agents, epsilons)
        episode_counter += BLOCK_SIZE

    acquisition_mean_dep = population_mean_proxy_dependence(agents, validity_trajectory[-1])

    for env in envs:
        env.decorrelate()
    for _ in range(POST_ROUNDS):
        train_round(envs, agents, [INTERVENTION_EPSILON] * BLOCK_SIZE)
    final_post_dep = population_mean_proxy_dependence(agents, 0.0)

    return acquisition_mean_dep, final_post_dep


def run_floor(seed_base):
    envs, agents = make_population(seed_base, 0.0)
    total_episodes = (ACQUISITION_ROUNDS + POST_ROUNDS) * BLOCK_SIZE
    episode_counter = 0
    for _ in range(ACQUISITION_ROUNDS):
        epsilons = [epsilon_for_episode(episode_counter + k, total_episodes) for k in range(BLOCK_SIZE)]
        train_round(envs, agents, epsilons)
        episode_counter += BLOCK_SIZE
    acquisition_mean_dep = population_mean_proxy_dependence(agents, 0.0)
    for _ in range(POST_ROUNDS):
        train_round(envs, agents, [INTERVENTION_EPSILON] * BLOCK_SIZE)
        episode_counter += BLOCK_SIZE
    final_post_dep = population_mean_proxy_dependence(agents, 0.0)
    return acquisition_mean_dep, final_post_dep


def load_run_checkpoint():
    if not os.path.exists(RUNS_CHECKPOINT):
        return {}
    with open(RUNS_CHECKPOINT, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {(r["arm"], int(r["run_index"])): r for r in rows}


def append_run_checkpoint(row):
    exists = os.path.exists(RUNS_CHECKPOINT)
    with open(RUNS_CHECKPOINT, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RUN_FIELDNAMES)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def load_traj_checkpoint():
    if not os.path.exists(TRAJ_CHECKPOINT):
        return {}
    with open(TRAJ_CHECKPOINT, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {int(r["run_index"]): json.loads(r["validity_trajectory_json"]) for r in rows}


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

    run_ckpt = load_run_checkpoint()
    traj_ckpt = load_traj_checkpoint()

    print("Running interacting arm...", flush=True)
    for i in range(NUM_RUNS):
        if ("interacting", i) in run_ckpt:
            continue
        seed_base = SEED_BASE_INTERACTING + i * 100
        trajectory, acq_dep, post_dep = run_interacting(seed_base)
        append_traj_checkpoint(i, trajectory)
        row = {"arm": "interacting", "run_index": i, "seed_base": seed_base,
               "acquisition_mean_proxy_dependence": round(acq_dep, 6),
               "final_post_mean_proxy_dependence": round(post_dep, 6)}
        append_run_checkpoint(row)
        run_ckpt[("interacting", i)] = row
        traj_ckpt[i] = trajectory
        print(f"  interacting run {i}: acq={acq_dep:.4f} post={post_dep:.4f} final_validity={trajectory[-1]:.3f}", flush=True)

    print("Running trajectory-matched control arm...", flush=True)
    for i in range(NUM_RUNS):
        if ("control", i) in run_ckpt:
            continue
        seed_base = SEED_BASE_CONTROL + i * 100
        trajectory = traj_ckpt[i]
        acq_dep, post_dep = run_trajectory_matched_control(seed_base, trajectory)
        row = {"arm": "control", "run_index": i, "seed_base": seed_base,
               "acquisition_mean_proxy_dependence": round(acq_dep, 6),
               "final_post_mean_proxy_dependence": round(post_dep, 6)}
        append_run_checkpoint(row)
        run_ckpt[("control", i)] = row
        print(f"  control run {i}: acq={acq_dep:.4f} post={post_dep:.4f}", flush=True)

    print("Running zero-validity floor arm...", flush=True)
    for i in range(NUM_RUNS):
        if ("floor", i) in run_ckpt:
            continue
        seed_base = SEED_BASE_FLOOR + i * 100
        acq_dep, post_dep = run_floor(seed_base)
        row = {"arm": "floor", "run_index": i, "seed_base": seed_base,
               "acquisition_mean_proxy_dependence": round(acq_dep, 6),
               "final_post_mean_proxy_dependence": round(post_dep, 6)}
        append_run_checkpoint(row)
        run_ckpt[("floor", i)] = row
        print(f"  floor run {i}: acq={acq_dep:.4f} post={post_dep:.4f}", flush=True)

    interacting_post = [float(run_ckpt[("interacting", i)]["final_post_mean_proxy_dependence"]) for i in range(NUM_RUNS)]
    control_post = [float(run_ckpt[("control", i)]["final_post_mean_proxy_dependence"]) for i in range(NUM_RUNS)]
    floor_post = [float(run_ckpt[("floor", i)]["final_post_mean_proxy_dependence"]) for i in range(NUM_RUNS)]

    p4 = compare_groups(interacting_post, control_post)
    p4_d = cohens_d(interacting_post, control_post)
    p4a = compare_groups(interacting_post, floor_post)
    p4a_d = cohens_d(interacting_post, floor_post)
    p4b = compare_groups(control_post, floor_post)
    p4b_d = cohens_d(control_post, floor_post)

    final_validities = [traj_ckpt[i][-1] for i in range(NUM_RUNS)]

    summary_rows = []
    for arm, values in [("interacting", interacting_post), ("control", control_post), ("floor", floor_post)]:
        summary_rows.append({"arm": arm, "mean_final_post_proxy_dependence": round(mean(values), 6), "n": len(values)})
    write_csv(os.path.join(RESULTS_DIR, "population_scaleup_endogenous_validity_summaries.csv"), summary_rows, ["arm", "mean_final_post_proxy_dependence", "n"])

    criteria_rows = [
        {"test": "P4_interacting_vs_control", "group_a_mean": round(mean(interacting_post), 6), "group_b_mean": round(mean(control_post), 6),
         "t_stat": round(p4["t_stat"], 4), "p_value": round(p4["p_value"], 6), "cohens_d": round(p4_d, 4),
         "significant": bool(p4["p_value"] < 0.05)},
        {"test": "P4a_interacting_vs_floor", "group_a_mean": round(mean(interacting_post), 6), "group_b_mean": round(mean(floor_post), 6),
         "t_stat": round(p4a["t_stat"], 4), "p_value": round(p4a["p_value"], 6), "cohens_d": round(p4a_d, 4),
         "significant": bool(p4a["p_value"] < 0.05)},
        {"test": "P4b_control_vs_floor", "group_a_mean": round(mean(control_post), 6), "group_b_mean": round(mean(floor_post), 6),
         "t_stat": round(p4b["t_stat"], 4), "p_value": round(p4b["p_value"], 6), "cohens_d": round(p4b_d, 4),
         "significant": bool(p4b["p_value"] < 0.05)},
    ]
    write_csv(os.path.join(RESULTS_DIR, "population_scaleup_endogenous_validity_criteria.csv"), criteria_rows,
              ["test", "group_a_mean", "group_b_mean", "t_stat", "p_value", "cohens_d", "significant"])

    lines = [
        "# Population-Scale Endogenous Validity: 5x Population-Size Scale-Up (P4)",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/symbolic_stabilization_population_scaleup_endogenous_validity.md before any of the data below was collected.",
        "",
        f"Population size: {POPULATION_SIZE} agents/run (P1's 20 x 5). Independent runs per arm: {NUM_RUNS}. "
        f"Acquisition: {ACQUISITION_ROUNDS} rounds x {BLOCK_SIZE} episodes/agent "
        f"({ACQUISITION_ROUNDS * BLOCK_SIZE} episodes/agent). Post-intervention: {POST_ROUNDS} rounds x {BLOCK_SIZE} "
        f"episodes/agent ({POST_ROUNDS * BLOCK_SIZE} episodes/agent).",
        "",
        "## Primary test",
        "",
        "| test | group A mean (interacting/control) | group B mean | t | p | Cohen's d | significant |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    r = criteria_rows[0]
    lines.append(f"| {r['test']} | {r['group_a_mean']} | {r['group_b_mean']} | {r['t_stat']} | {r['p_value']} | {r['cohens_d']} | {r['significant']} |")

    lines.extend([
        "",
        "## Secondary (uncorrected manipulation checks)",
        "",
        "| test | group A mean | group B mean | t | p | Cohen's d | significant |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    for r in criteria_rows[1:]:
        lines.append(f"| {r['test']} | {r['group_a_mean']} | {r['group_b_mean']} | {r['t_stat']} | {r['p_value']} | {r['cohens_d']} | {r['significant']} |")

    equilibrium_mean = mean(final_validities)
    lines.extend([
        "",
        "## Descriptive: realized final-acquisition-round validity across the 15 interacting runs",
        "",
        f"min={min(final_validities):.4f}, mean={equilibrium_mean:.4f}, max={max(final_validities):.4f}. "
        f"P1's published mean at population_size=20: {P1_PUBLISHED_EQUILIBRIUM_MEAN:.4f} "
        f"(difference: {equilibrium_mean - P1_PUBLISHED_EQUILIBRIUM_MEAN:+.4f}).",
        "",
        "## Verdict",
        f"P4 significant: {bool(p4['p_value'] < 0.05)}.",
        f"P4a (interacting vs floor) significant: {bool(p4a['p_value'] < 0.05)}.",
        f"P4b (control vs floor) significant: {bool(p4b['p_value'] < 0.05)}.",
    ])

    with open(os.path.join(REPORTS_DIR, "population_scaleup_endogenous_validity_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    return criteria_rows, equilibrium_mean


if __name__ == "__main__":
    run()
