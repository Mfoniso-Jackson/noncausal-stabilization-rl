"""Symbolic Stabilization: Dose-Response Extension (N=6, N=7) experiment runner.

Pre-registered design: docs/symbolic_stabilization_dose_response_n6_n7.md.
Direct structural clone of
experiments/symbolic_stabilization_extended_dose_response_experiment.py,
generalized to N=6/N=7 and adding the secondary power-law-vs-floor model
comparison that pre-registration's criterion 4 calls for.
"""

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.stats import compare_groups, cohens_d
from experiments.symbolic_stabilization_identity_experiment import (
    ACQUISITION_EPISODES,
    BLOCK_SIZE,
    INTERVENTION_EPSILON,
    NUM_BLOCKS,
    SEEDS,
    MultiSymbolLinearAgentWrapper,
    epsilon_schedule,
    make_env,
    mean,
    read_metrics_for_symbol,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")
EXTENDED_SUMMARY_CSV = os.path.join(RESULTS_DIR, "symbolic_stabilization_extended_dose_response_summaries.csv")
SINGLE_SYMBOL_SUMMARY_CSV = os.path.join(RESULTS_DIR, "cue_validity_proxy_dependence_summaries.csv")
CHECKPOINT_CSV = os.path.join(RESULTS_DIR, "symbolic_stabilization_dose_response_n6_n7_checkpoint.csv")

VALIDITY = 0.95
N_VALUES = [6, 7]
TARGET_SYMBOLS = [0, 1]
FIELDNAMES = ["label", "num_symbols", "target_symbol", "seed", "acquisition_proxy_dependence", "final_proxy_dependence"]


def run_decorrelate_arm(num_symbols, target_symbol, seed):
    env = make_env([VALIDITY] * num_symbols, seed)
    agent = MultiSymbolLinearAgentWrapper(seed, env.feature_dim, env.action_count)
    for epsilon in epsilon_schedule(ACQUISITION_EPISODES):
        agent.train_episode(env, epsilon)
    _, acq_dep = read_metrics_for_symbol(agent, env, target_symbol)

    env.decorrelate(symbol_id=target_symbol)
    for _ in range(NUM_BLOCKS):
        for _ in range(BLOCK_SIZE):
            agent.train_episode(env, INTERVENTION_EPSILON)
    _, final_dep = read_metrics_for_symbol(agent, env, target_symbol)

    return {
        "label": f"decorrelate_{target_symbol}",
        "num_symbols": num_symbols,
        "target_symbol": target_symbol,
        "seed": seed,
        "acquisition_proxy_dependence": round(acq_dep, 6),
        "final_proxy_dependence": round(final_dep, 6),
    }


def run_naive_arm(num_symbols, target_symbol, seed):
    env = make_env([VALIDITY] * num_symbols, seed)
    env.decorrelate(symbol_id=target_symbol)
    agent = MultiSymbolLinearAgentWrapper(seed + 1_000_000, env.feature_dim, env.action_count)
    for _ in range(NUM_BLOCKS):
        for _ in range(BLOCK_SIZE):
            agent.train_episode(env, INTERVENTION_EPSILON)
    _, final_dep = read_metrics_for_symbol(agent, env, target_symbol)
    return {
        "label": f"naive_{target_symbol}",
        "num_symbols": num_symbols,
        "target_symbol": target_symbol,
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


def values_for(summaries, num_symbols, label):
    return [abs(r["final_proxy_dependence"]) for r in summaries if r["num_symbols"] == num_symbols and r["label"] == label]


def load_n5_decorrelate_0():
    with open(EXTENDED_SUMMARY_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [abs(float(r["final_proxy_dependence"])) for r in rows if r["num_symbols"] == "5" and r["label"] == "decorrelate_0"]


def load_single_symbol_decorrelate():
    expected_label = f"v{VALIDITY}_decorrelate"
    with open(SINGLE_SYMBOL_SUMMARY_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [abs(float(r["final_block_proxy_dependence"])) for r in rows if r["agent_type"] == "linear_raw" and r["label"] == expected_label]


def load_checkpoint():
    if not os.path.exists(CHECKPOINT_CSV):
        return []
    with open(CHECKPOINT_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["num_symbols"] = int(r["num_symbols"])
        r["target_symbol"] = int(r["target_symbol"])
        r["seed"] = int(r["seed"])
        r["acquisition_proxy_dependence"] = float(r["acquisition_proxy_dependence"]) if r["acquisition_proxy_dependence"] not in ("", "None") else None
        r["final_proxy_dependence"] = float(r["final_proxy_dependence"])
    return rows


def append_checkpoint(row):
    is_new = not os.path.exists(CHECKPOINT_CSV)
    with open(CHECKPOINT_CSV, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def write_csv(path, rows, fieldnames):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def power_law_floor(n, a, b, d):
    import numpy as np

    return a * np.power(n, b) + d


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    done = load_checkpoint()
    done_keys = {(r["label"], r["num_symbols"], r["target_symbol"], r["seed"]) for r in done}
    summaries = list(done)

    for n in N_VALUES:
        for target in TARGET_SYMBOLS:
            for seed in SEEDS:
                key_d = (f"decorrelate_{target}", n, target, seed)
                if key_d not in done_keys:
                    print(f"dose-response-n6n7 N={n} decorrelate_{target} seed={seed}", flush=True)
                    row = run_decorrelate_arm(n, target, seed)
                    append_checkpoint(row)
                    summaries.append(row)
                key_n = (f"naive_{target}", n, target, seed)
                if key_n not in done_keys:
                    print(f"dose-response-n6n7 N={n} naive_{target} seed={seed}", flush=True)
                    row = run_naive_arm(n, target, seed)
                    append_checkpoint(row)
                    summaries.append(row)

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_dose_response_n6_n7_summaries.csv"),
        summaries,
        FIELDNAMES,
    )

    results = []
    per_n_sym0 = {}

    # 1. Own-effect replication.
    for n in N_VALUES:
        for target in TARGET_SYMBOLS:
            decorrelate = values_for(summaries, n, f"decorrelate_{target}")
            naive = values_for(summaries, n, f"naive_{target}")
            if target == 0:
                per_n_sym0[n] = decorrelate
            test = compare_groups(decorrelate, naive)
            d = cohens_d(decorrelate, naive)
            results.append(
                {
                    "test": f"own_effect_N{n}_symbol_{target}",
                    "group_a_mean": round(mean(decorrelate), 6),
                    "group_b_mean": round(mean(naive), 6),
                    "t_stat": round(float(test["t_stat"]), 6),
                    "p_value": round(float(test["p_value"]), 6),
                    "cohens_d": round(float(d), 6),
                }
            )

    # 2. Dose-response continuation.
    n5 = load_n5_decorrelate_0()
    n1 = load_single_symbol_decorrelate()
    for name, group_a, group_b in (
        ("N6_vs_N5", per_n_sym0[6], n5),
        ("N7_vs_N6", per_n_sym0[7], per_n_sym0[6]),
        ("N7_vs_N1", per_n_sym0[7], n1),
    ):
        test = compare_groups(group_a, group_b)
        d = cohens_d(group_a, group_b)
        results.append(
            {
                "test": name,
                "group_a_mean": round(mean(group_a), 6),
                "group_b_mean": round(mean(group_b), 6),
                "t_stat": round(float(test["t_stat"]), 6),
                "p_value": round(float(test["p_value"]), 6),
                "cohens_d": round(float(d), 6),
            }
        )

    # 3. Symmetry at each N.
    for n in N_VALUES:
        sym0 = values_for(summaries, n, "decorrelate_0")
        sym1 = values_for(summaries, n, "decorrelate_1")
        test = compare_groups(sym0, sym1)
        d = cohens_d(sym0, sym1)
        results.append(
            {
                "test": f"symmetry_check_N{n}",
                "group_a_mean": round(mean(sym0), 6),
                "group_b_mean": round(mean(sym1), 6),
                "t_stat": round(float(test["t_stat"]), 6),
                "p_value": round(float(test["p_value"]), 6),
                "cohens_d": round(float(d), 6),
            }
        )

    adjusted = holm_bonferroni([r["p_value"] for r in results])
    for r, adj in zip(results, adjusted):
        r["holm_adjusted_p"] = round(adj, 6)
        r["significant"] = bool(adj < 0.05)

    write_csv(
        os.path.join(RESULTS_DIR, "symbolic_stabilization_dose_response_n6_n7_criteria.csv"),
        results,
        ["test", "group_a_mean", "group_b_mean", "t_stat", "p_value", "holm_adjusted_p", "cohens_d", "significant"],
    )

    # 4. Secondary exploratory model comparison, N=1..7, symbol 0 only.
    import numpy as np

    from analysis.fit_dose_response_model import fit_and_score, load_n1, load_n2, load_n3, load_n4_n5, power_law

    by_n = dict(zip((1, 2, 3, 4, 5), (load_n1(), load_n2(), load_n3(), *load_n4_n5())))
    by_n[6] = per_n_sym0[6]
    by_n[7] = per_n_sym0[7]

    n_arr, y_arr = [], []
    for n_val, vals in by_n.items():
        n_arr.extend([n_val] * len(vals))
        y_arr.extend(vals)
    n_arr = np.array(n_arr, dtype=float)
    y_arr = np.array(y_arr, dtype=float)

    power_fit = fit_and_score("power_law", power_law, n_arr, y_arr, [0.11, -1.0], 2)
    floor_fit = fit_and_score("power_law_floor", power_law_floor, n_arr, y_arr, [0.11, -1.0, 0.0], 3)

    model_lines = [
        "",
        "## Secondary exploratory model comparison (N=1..7, 105 raw observations; symbol 0 only)",
        "",
        f"Power law: a={power_fit['params'][0]:.4f}, b={power_fit['params'][1]:.4f}, AIC={power_fit['aic']:.1f}, BIC={power_fit['bic']:.1f}, R2={power_fit['r_squared']:.4f}",
        f"Power law + floor: a={floor_fit['params'][0]:.4f}, b={floor_fit['params'][1]:.4f}, d={floor_fit['params'][2]:.4f} (SE {floor_fit['param_errs'][2]:.4f}), AIC={floor_fit['aic']:.1f}, BIC={floor_fit['bic']:.1f}, R2={floor_fit['r_squared']:.4f}",
        f"AIC difference (floor - power): {floor_fit['aic'] - power_fit['aic']:.2f}",
    ]

    def result_for(name):
        return next(r for r in results if r["test"] == name)

    lines = [
        "# Symbolic Stabilization: Dose-Response Extension (N=6, N=7)",
        "",
        "## Pre-registration",
        "Design and criteria were written and committed in docs/symbolic_stabilization_dose_response_n6_n7.md before any of the data below was collected. Holm-Bonferroni correction applied across the full 9-test confirmatory family; the model comparison below is explicitly secondary/exploratory, per the pre-registration.",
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

    lines.extend(
        [
            "",
            "## Dose-response summary",
            f"N=1: {mean(n1):.4f}",
            f"N=5: {mean(n5):.4f}",
            f"N=6: {mean(per_n_sym0[6]):.4f}",
            f"N=7: {mean(per_n_sym0[7]):.4f}",
            "",
            f"N=6 different from N=5 (corrected): {result_for('N6_vs_N5')['significant']}.",
            f"N=7 different from N=6 (corrected): {result_for('N7_vs_N6')['significant']}.",
            f"N=7 different from N=1 (corrected): {result_for('N7_vs_N1')['significant']}.",
            f"Symmetry holds at N=6 (corrected, expected False): {result_for('symmetry_check_N6')['significant']}.",
            f"Symmetry holds at N=7 (corrected, expected False): {result_for('symmetry_check_N7')['significant']}.",
        ]
    )
    lines.extend(model_lines)

    with open(os.path.join(REPORTS_DIR, "symbolic_stabilization_dose_response_n6_n7_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return results


if __name__ == "__main__":
    run()
