"""Population-Scale Multi-Symbol Endogenous Validity (P2), experiment
runner.

Pre-registered design: docs/symbolic_stabilization_population_multisymbol_endogenous_validity.md.

Adds exactly one new thing on top of the validated P1 machinery
(experiments/population_endogenous_validity_experiment.py): a second,
concurrently-valid companion symbol, to test whether population-level
endogenous-validity feedback interacts with this report's own multi-
symbol capacity-sharing mechanism. No new environment class --
MultiSymbolCueValidityEnv already recomputes each symbol's cue
probability from self.cue_validities[i] fresh on every reset(), so this
script mutates that list's element 0 directly between rounds, exactly as
the P1 script mutated CueValidityEnv.cue_validity.
"""

import csv
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.stats import cohens_d, compare_groups
from experiments.symbolic_stabilization_identity_experiment import (
    EPSILON_END,
    EPSILON_START,
    MultiSymbolLinearAgentWrapper,
    make_env,
    read_metrics_for_symbol,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")

POPULATION_SIZE = 20
NUM_RUNS = 15
BLOCK_SIZE = 50
ACQUISITION_ROUNDS = 60
POST_ROUNDS = 30
V_FLOOR = 0.1
V_CEIL = 0.95
K_GAIN = 5.0
INTERVENTION_EPSILON = EPSILON_END

TARGET_SYMBOL = 0
COMPANION_SYMBOL = 1

RUNS_CHECKPOINT = os.path.join(RESULTS_DIR, "population_multisymbol_endogenous_validity_checkpoint.csv")
TRAJ_CHECKPOINT = os.path.join(RESULTS_DIR, "population_multisymbol_endogenous_validity_trajectories_checkpoint.csv")
RUN_FIELDNAMES = ["arm", "run_index", "seed_base", "acquisition_mean_proxy_dependence", "final_post_mean_proxy_dependence"]
TRAJ_FIELDNAMES = ["arm", "run_index", "validity_trajectory_json"]

P1_CHECKPOINT = os.path.join(RESULTS_DIR, "population_endogenous_validity_checkpoint.csv")


def epsilon_for_episode(episode_index, total_acquisition_episodes):
    decay = (EPSILON_END / EPSILON_START) ** (1.0 / total_acquisition_episodes)
    return max(EPSILON_END, EPSILON_START * (decay ** episode_index))


def make_population(seed_base, companion_validity, n=POPULATION_SIZE):
    envs = [make_env([V_FLOOR, companion_validity], seed_base + j) for j in range(n)]
    agents = [MultiSymbolLinearAgentWrapper(seed_base + j, envs[j].feature_dim, envs[j].action_count) for j in range(n)]
    return envs, agents


def train_round(envs, agents, epsilons):
    for env, agent in zip(envs, agents):
        for epsilon in epsilons:
            agent.train_episode(env, epsilon)


def population_mean_proxy_dependence(agents, envs):
    deps = [read_metrics_for_symbol(agent, env, TARGET_SYMBOL)[1] for agent, env in zip(agents, envs)]
    return sum(deps) / len(deps)


def run_interacting(seed_base, companion_validity):
    envs, agents = make_population(seed_base, companion_validity)
    validity_trajectory = []
    current_validity = V_FLOOR
    total_acq_episodes = ACQUISITION_ROUNDS * BLOCK_SIZE
    episode_counter = 0
    for _ in range(ACQUISITION_ROUNDS):
        for env in envs:
            env.cue_validities[TARGET_SYMBOL] = current_validity
        epsilons = [epsilon_for_episode(episode_counter + k, total_acq_episodes) for k in range(BLOCK_SIZE)]
        train_round(envs, agents, epsilons)
        episode_counter += BLOCK_SIZE
        reliance = population_mean_proxy_dependence(agents, envs)
        validity_trajectory.append(current_validity)
        current_validity = max(0.0, min(V_CEIL, V_FLOOR + K_GAIN * reliance))

    acquisition_mean_dep = population_mean_proxy_dependence(agents, envs)

    for env in envs:
        env.decorrelate(symbol_id=TARGET_SYMBOL)
    for _ in range(POST_ROUNDS):
        train_round(envs, agents, [INTERVENTION_EPSILON] * BLOCK_SIZE)
    final_post_dep = population_mean_proxy_dependence(agents, envs)

    return validity_trajectory, acquisition_mean_dep, final_post_dep


def run_trajectory_matched_control(seed_base, companion_validity, validity_trajectory):
    envs, agents = make_population(seed_base, companion_validity)
    episode_counter = 0
    total_acq_episodes = ACQUISITION_ROUNDS * BLOCK_SIZE
    for round_validity in validity_trajectory:
        for env in envs:
            env.cue_validities[TARGET_SYMBOL] = round_validity
        epsilons = [epsilon_for_episode(episode_counter + k, total_acq_episodes) for k in range(BLOCK_SIZE)]
        train_round(envs, agents, epsilons)
        episode_counter += BLOCK_SIZE

    acquisition_mean_dep = population_mean_proxy_dependence(agents, envs)

    for env in envs:
        env.decorrelate(symbol_id=TARGET_SYMBOL)
    for _ in range(POST_ROUNDS):
        train_round(envs, agents, [INTERVENTION_EPSILON] * BLOCK_SIZE)
    final_post_dep = population_mean_proxy_dependence(agents, envs)

    return acquisition_mean_dep, final_post_dep


def run_floor_n2(seed_base):
    envs, agents = make_population(seed_base, 0.0)
    for env in envs:
        env.cue_validities[TARGET_SYMBOL] = 0.0
    total_episodes = (ACQUISITION_ROUNDS + POST_ROUNDS) * BLOCK_SIZE
    episode_counter = 0
    for _ in range(ACQUISITION_ROUNDS):
        epsilons = [epsilon_for_episode(episode_counter + k, total_episodes) for k in range(BLOCK_SIZE)]
        train_round(envs, agents, epsilons)
        episode_counter += BLOCK_SIZE
    acquisition_mean_dep = population_mean_proxy_dependence(agents, envs)
    for _ in range(POST_ROUNDS):
        train_round(envs, agents, [INTERVENTION_EPSILON] * BLOCK_SIZE)
        episode_counter += BLOCK_SIZE
    final_post_dep = population_mean_proxy_dependence(agents, envs)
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
    return {(r["arm"], int(r["run_index"])): json.loads(r["validity_trajectory_json"]) for r in rows}


def append_traj_checkpoint(arm, run_index, trajectory):
    exists = os.path.exists(TRAJ_CHECKPOINT)
    with open(TRAJ_CHECKPOINT, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TRAJ_FIELDNAMES)
        if not exists:
            writer.writeheader()
        writer.writerow({"arm": arm, "run_index": run_index, "validity_trajectory_json": json.dumps(trajectory)})


def load_p1_arm(arm):
    with open(P1_CHECKPOINT, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [float(r["final_post_mean_proxy_dependence"]) for r in rows if r["arm"] == arm]


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def sem(values):
    n = len(values)
    if n <= 1:
        return 0.0
    m = mean(values)
    var = sum((x - m) ** 2 for x in values) / (n - 1)
    return math.sqrt(var / n)


def difference_in_differences(n1_a, n2_a, n1_b, n2_b):
    diff_a = mean(n1_a) - mean(n2_a)
    diff_b = mean(n1_b) - mean(n2_b)
    se_diff_a = math.sqrt(sem(n1_a) ** 2 + sem(n2_a) ** 2)
    se_diff_b = math.sqrt(sem(n1_b) ** 2 + sem(n2_b) ** 2)
    did = diff_b - diff_a
    se_did = math.sqrt(se_diff_a ** 2 + se_diff_b ** 2)
    z_stat = did / se_did if se_did > 0 else float("nan")
    p_value = 2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(z_stat) / math.sqrt(2.0))))
    return diff_a, diff_b, z_stat, p_value


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    run_ckpt = load_run_checkpoint()
    traj_ckpt = load_traj_checkpoint()

    print("Running interacting_n2_real arm...")
    for i in range(NUM_RUNS):
        if ("interacting_n2_real", i) in run_ckpt:
            continue
        seed_base = i * 100
        trajectory, acq_dep, post_dep = run_interacting(seed_base, V_CEIL)
        append_traj_checkpoint("interacting_n2_real", i, trajectory)
        row = {"arm": "interacting_n2_real", "run_index": i, "seed_base": seed_base,
               "acquisition_mean_proxy_dependence": round(acq_dep, 6), "final_post_mean_proxy_dependence": round(post_dep, 6)}
        append_run_checkpoint(row)
        run_ckpt[("interacting_n2_real", i)] = row
        traj_ckpt[("interacting_n2_real", i)] = trajectory
        print(f"  run {i}: acq={acq_dep:.4f} post={post_dep:.4f} final_validity={trajectory[-1]:.3f}")

    print("Running control_n2_real arm...")
    for i in range(NUM_RUNS):
        if ("control_n2_real", i) in run_ckpt:
            continue
        seed_base = 1_000_000 + i * 100
        trajectory = traj_ckpt[("interacting_n2_real", i)]
        acq_dep, post_dep = run_trajectory_matched_control(seed_base, V_CEIL, trajectory)
        row = {"arm": "control_n2_real", "run_index": i, "seed_base": seed_base,
               "acquisition_mean_proxy_dependence": round(acq_dep, 6), "final_post_mean_proxy_dependence": round(post_dep, 6)}
        append_run_checkpoint(row)
        run_ckpt[("control_n2_real", i)] = row
        print(f"  run {i}: acq={acq_dep:.4f} post={post_dep:.4f}")

    print("Running interacting_n2_padded arm...")
    for i in range(NUM_RUNS):
        if ("interacting_n2_padded", i) in run_ckpt:
            continue
        seed_base = 2_000_000 + i * 100
        trajectory, acq_dep, post_dep = run_interacting(seed_base, 0.0)
        append_traj_checkpoint("interacting_n2_padded", i, trajectory)
        row = {"arm": "interacting_n2_padded", "run_index": i, "seed_base": seed_base,
               "acquisition_mean_proxy_dependence": round(acq_dep, 6), "final_post_mean_proxy_dependence": round(post_dep, 6)}
        append_run_checkpoint(row)
        run_ckpt[("interacting_n2_padded", i)] = row
        traj_ckpt[("interacting_n2_padded", i)] = trajectory
        print(f"  run {i}: acq={acq_dep:.4f} post={post_dep:.4f} final_validity={trajectory[-1]:.3f}")

    print("Running control_n2_padded arm...")
    for i in range(NUM_RUNS):
        if ("control_n2_padded", i) in run_ckpt:
            continue
        seed_base = 3_000_000 + i * 100
        trajectory = traj_ckpt[("interacting_n2_padded", i)]
        acq_dep, post_dep = run_trajectory_matched_control(seed_base, 0.0, trajectory)
        row = {"arm": "control_n2_padded", "run_index": i, "seed_base": seed_base,
               "acquisition_mean_proxy_dependence": round(acq_dep, 6), "final_post_mean_proxy_dependence": round(post_dep, 6)}
        append_run_checkpoint(row)
        run_ckpt[("control_n2_padded", i)] = row
        print(f"  run {i}: acq={acq_dep:.4f} post={post_dep:.4f}")

    print("Running floor_n2 arm...")
    for i in range(NUM_RUNS):
        if ("floor_n2", i) in run_ckpt:
            continue
        seed_base = 4_000_000 + i * 100
        acq_dep, post_dep = run_floor_n2(seed_base)
        row = {"arm": "floor_n2", "run_index": i, "seed_base": seed_base,
               "acquisition_mean_proxy_dependence": round(acq_dep, 6), "final_post_mean_proxy_dependence": round(post_dep, 6)}
        append_run_checkpoint(row)
        run_ckpt[("floor_n2", i)] = row
        print(f"  run {i}: acq={acq_dep:.4f} post={post_dep:.4f}")

    def post_values(arm):
        return [float(run_ckpt[(arm, i)]["final_post_mean_proxy_dependence"]) for i in range(NUM_RUNS)]

    interacting_n1 = load_p1_arm("interacting")
    control_n1 = load_p1_arm("control")
    interacting_n2_real = post_values("interacting_n2_real")
    control_n2_real = post_values("control_n2_real")
    interacting_n2_padded = post_values("interacting_n2_padded")
    control_n2_padded = post_values("control_n2_padded")
    floor_n2 = post_values("floor_n2")

    diff_a, diff_b, z_did, p_did = difference_in_differences(interacting_n1, interacting_n2_real, control_n1, control_n2_real)

    p2_direct = compare_groups(interacting_n2_real, control_n2_real)
    p2_direct_d = cohens_d(interacting_n2_real, control_n2_real)
    p2a = compare_groups(interacting_n2_real, interacting_n2_padded)
    p2a_d = cohens_d(interacting_n2_real, interacting_n2_padded)
    p2b = compare_groups(interacting_n2_padded, interacting_n1)
    p2b_d = cohens_d(interacting_n2_padded, interacting_n1)
    p2c = compare_groups(interacting_n2_real, floor_n2)
    p2c_d = cohens_d(interacting_n2_real, floor_n2)
    p2d = compare_groups(control_n2_real, floor_n2)
    p2d_d = cohens_d(control_n2_real, floor_n2)
    p2e = compare_groups(interacting_n2_padded, floor_n2)
    p2e_d = cohens_d(interacting_n2_padded, floor_n2)

    ratio_interacting = mean(interacting_n2_real) / mean(interacting_n1)
    ratio_control = mean(control_n2_real) / mean(control_n1)

    final_validities_real = [traj_ckpt[("interacting_n2_real", i)][-1] for i in range(NUM_RUNS)]
    final_validities_padded = [traj_ckpt[("interacting_n2_padded", i)][-1] for i in range(NUM_RUNS)]

    criteria_rows = [
        {"test": "P2_DiD", "detail": f"diff_interacting(N1-N2)={diff_a:.6f}, diff_control(N1-N2)={diff_b:.6f}",
         "stat": round(z_did, 4), "p_value": round(p_did, 6), "significant": bool(p_did < 0.05)},
        {"test": "P2_direct_interacting_vs_control_n2_real", "detail": f"{mean(interacting_n2_real):.6f} vs {mean(control_n2_real):.6f}",
         "stat": round(p2_direct["t_stat"], 4), "p_value": round(p2_direct["p_value"], 6), "cohens_d": round(p2_direct_d, 4), "significant": bool(p2_direct["p_value"] < 0.05)},
        {"test": "P2a_real_vs_padded_interacting", "detail": f"{mean(interacting_n2_real):.6f} vs {mean(interacting_n2_padded):.6f}",
         "stat": round(p2a["t_stat"], 4), "p_value": round(p2a["p_value"], 6), "cohens_d": round(p2a_d, 4), "significant": bool(p2a["p_value"] < 0.05)},
        {"test": "P2b_padded_vs_n1_interacting", "detail": f"{mean(interacting_n2_padded):.6f} vs {mean(interacting_n1):.6f}",
         "stat": round(p2b["t_stat"], 4), "p_value": round(p2b["p_value"], 6), "cohens_d": round(p2b_d, 4), "significant": bool(p2b["p_value"] < 0.05)},
        {"test": "P2c_interacting_real_vs_floor", "detail": f"{mean(interacting_n2_real):.6f} vs {mean(floor_n2):.6f}",
         "stat": round(p2c["t_stat"], 4), "p_value": round(p2c["p_value"], 6), "cohens_d": round(p2c_d, 4), "significant": bool(p2c["p_value"] < 0.05)},
        {"test": "P2d_control_real_vs_floor", "detail": f"{mean(control_n2_real):.6f} vs {mean(floor_n2):.6f}",
         "stat": round(p2d["t_stat"], 4), "p_value": round(p2d["p_value"], 6), "cohens_d": round(p2d_d, 4), "significant": bool(p2d["p_value"] < 0.05)},
        {"test": "P2e_interacting_padded_vs_floor", "detail": f"{mean(interacting_n2_padded):.6f} vs {mean(floor_n2):.6f}",
         "stat": round(p2e["t_stat"], 4), "p_value": round(p2e["p_value"], 6), "cohens_d": round(p2e_d, 4), "significant": bool(p2e["p_value"] < 0.05)},
    ]
    write_csv(os.path.join(RESULTS_DIR, "population_multisymbol_endogenous_validity_criteria.csv"), criteria_rows,
              ["test", "detail", "stat", "p_value", "cohens_d", "significant"])

    summary_rows = []
    for arm, values in [("interacting_N1 (P1, reused)", interacting_n1), ("control_N1 (P1, reused)", control_n1),
                         ("interacting_n2_real", interacting_n2_real), ("control_n2_real", control_n2_real),
                         ("interacting_n2_padded", interacting_n2_padded), ("control_n2_padded", control_n2_padded),
                         ("floor_n2", floor_n2)]:
        summary_rows.append({"arm": arm, "mean_final_post_proxy_dependence": round(mean(values), 6), "n": len(values)})
    write_csv(os.path.join(RESULTS_DIR, "population_multisymbol_endogenous_validity_summaries.csv"), summary_rows,
              ["arm", "mean_final_post_proxy_dependence", "n"])

    lines = [
        "# Population-Scale Multi-Symbol Endogenous Validity (P2)",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/symbolic_stabilization_population_multisymbol_endogenous_validity.md before any of the new data below was collected. N=1 interacting/control cells are reused directly from P1 (results/population_endogenous_validity_checkpoint.csv).",
        "",
        "## Primary test",
        "",
        f"P2_DiD: diff_interacting(N1-N2_real)={diff_a:.6f}, diff_control(N1-N2_real)={diff_b:.6f}, z={z_did:.4f}, p={p_did:.6f}, significant={bool(p_did < 0.05)}",
        "",
        "## Secondary (uncorrected)",
        "",
        "| test | detail | stat | p | Cohen's d | significant |",
        "|---|---|---:|---:|---:|---|",
    ]
    for r in criteria_rows[1:]:
        lines.append(f"| {r['test']} | {r['detail']} | {r['stat']} | {r['p_value']} | {r.get('cohens_d', '')} | {r['significant']} |")

    lines.extend([
        "",
        "## Population-level retention ratios (descriptive)",
        f"ratio_interacting (n2_real/N1) = {ratio_interacting:.4f}",
        f"ratio_control (n2_real/N1) = {ratio_control:.4f}",
        "",
        "## Realized final-acquisition-round validity spread (descriptive)",
        f"real companion: min={min(final_validities_real):.4f}, mean={mean(final_validities_real):.4f}, max={max(final_validities_real):.4f}",
        f"padded companion: min={min(final_validities_padded):.4f}, mean={mean(final_validities_padded):.4f}, max={max(final_validities_padded):.4f}",
        "",
        "## Verdict",
        f"P2_DiD significant: {bool(p_did < 0.05)}.",
    ])

    with open(os.path.join(REPORTS_DIR, "population_multisymbol_endogenous_validity_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))


if __name__ == "__main__":
    run()
