"""Exploratory model comparison for the symbol-count dose-response
(N=1..5), fit to all 75 raw per-seed observations rather than the 5
per-N means, specifically to avoid the under-powered, mean-only
curve-fitting this project's own audit criticized in the pre-existing
uncertainty pipeline (docs/symbolic_stabilization_audit.md Section 2).

This is explicitly exploratory, post-hoc analysis on already-collected
data, not a new pre-registered hypothesis test: no experiment is run
here. Flagged as such in docs/symbolic_stabilization_dose_response_model.md.
"""

import csv
import os
import sys

import numpy as np
from scipy.optimize import curve_fit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")


def load_n1():
    path = os.path.join(RESULTS_DIR, "cue_validity_proxy_dependence_summaries.csv")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [abs(float(r["final_block_proxy_dependence"])) for r in rows if r["agent_type"] == "linear_raw" and r["label"] == "v0.95_decorrelate"]


def load_n2():
    path = os.path.join(RESULTS_DIR, "symbolic_stabilization_identity_summaries.csv")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [abs(float(r["final_proxy_dependence_target"])) for r in rows if r["label"] == "decorrelate_0"]


def load_n3():
    path = os.path.join(RESULTS_DIR, "symbolic_stabilization_three_symbol_summaries.csv")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [abs(float(r["final_proxy_dependence_0"])) for r in rows if r["label"] == "decorrelate_0"]


def load_n4_n5():
    path = os.path.join(RESULTS_DIR, "symbolic_stabilization_extended_dose_response_summaries.csv")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    n4 = [abs(float(r["final_proxy_dependence"])) for r in rows if r["label"] == "decorrelate_0" and r["num_symbols"] == "4"]
    n5 = [abs(float(r["final_proxy_dependence"])) for r in rows if r["label"] == "decorrelate_0" and r["num_symbols"] == "5"]
    return n4, n5


def power_law(n, a, b):
    return a * np.power(n, b)


def hyperbolic_offset(n, a, c):
    return a / (n + c)


def exponential(n, a, b):
    return a * np.exp(b * n)


def linear(n, a, b):
    return a + b * n


def aic(rss, n_obs, n_params):
    return n_obs * np.log(rss / n_obs) + 2 * n_params


def bic(rss, n_obs, n_params):
    return n_obs * np.log(rss / n_obs) + n_params * np.log(n_obs)


def fit_and_score(name, func, n_arr, y_arr, p0, n_params):
    try:
        popt, pcov = curve_fit(func, n_arr, y_arr, p0=p0, maxfev=20000)
    except RuntimeError as e:
        return {"model": name, "params": None, "rss": None, "aic": None, "bic": None, "r_squared": None, "error": str(e)}
    pred = func(n_arr, *popt)
    residuals = y_arr - pred
    rss = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
    r_squared = 1.0 - rss / ss_tot
    param_errs = np.sqrt(np.diag(pcov)) if pcov is not None and np.all(np.isfinite(pcov)) else [float("nan")] * n_params
    return {
        "model": name,
        "params": [round(float(p), 6) for p in popt],
        "param_errs": [round(float(e), 6) for e in param_errs],
        "rss": round(rss, 8),
        "aic": round(aic(rss, len(y_arr), n_params), 4),
        "bic": round(bic(rss, len(y_arr), n_params), 4),
        "r_squared": round(r_squared, 6),
        "error": None,
    }


def run():
    os.makedirs(REPORTS_DIR, exist_ok=True)

    n1 = load_n1()
    n2 = load_n2()
    n3 = load_n3()
    n4, n5 = load_n4_n5()
    by_n = {1: n1, 2: n2, 3: n3, 4: n4, 5: n5}

    n_arr = []
    y_arr = []
    for n, values in by_n.items():
        n_arr.extend([n] * len(values))
        y_arr.extend(values)
    n_arr = np.array(n_arr, dtype=float)
    y_arr = np.array(y_arr, dtype=float)

    means = {n: float(np.mean(v)) for n, v in by_n.items()}
    sems = {n: float(np.std(v, ddof=1) / np.sqrt(len(v))) for n, v in by_n.items()}

    candidates = [
        ("power_law (a * N^b)", power_law, [0.11, -1.0], 2),
        ("hyperbolic_offset (a / (N + c))", hyperbolic_offset, [0.11, 0.0], 2),
        ("exponential (a * exp(b*N))", exponential, [0.11, -0.5], 2),
        ("linear (a + b*N)", linear, [0.11, -0.02], 2),
    ]

    results = [fit_and_score(name, func, n_arr, y_arr, p0, k) for name, func, p0, k in candidates]
    results_with_aic = [r for r in results if r["aic"] is not None]
    results_with_aic.sort(key=lambda r: r["aic"])
    best = results_with_aic[0] if results_with_aic else None

    lines = [
        "# Exploratory Model Comparison: Symbol-Count Dose-Response",
        "",
        "## Status",
        "This is exploratory, post-hoc analysis on already-collected data (docs/symbolic_stabilization_three_symbol_experiment.md, docs/symbolic_stabilization_extended_dose_response.md), not a new pre-registered hypothesis test. No experiment was run to produce this; all 75 observations (15 seeds x 5 values of N) were already committed before this analysis.",
        "",
        "## Per-N summary (for reference; the fits below use all 75 raw observations, not these means)",
        "",
        "| N | mean | SEM | n |",
        "|---:|---:|---:|---:|",
    ]
    for n in sorted(by_n):
        lines.append(f"| {n} | {means[n]:.4f} | {sems[n]:.4f} | {len(by_n[n])} |")

    lines.extend(
        [
            "",
            "## Candidate model fits (nonlinear least squares, all 75 raw observations)",
            "",
            "| model | params (+/- SE) | R-squared | RSS | AIC | BIC |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for r in results:
        if r["error"]:
            lines.append(f"| {r['model']} | fit failed: {r['error']} | -- | -- | -- | -- |")
            continue
        param_str = ", ".join(f"{p:.4f}+/-{e:.4f}" for p, e in zip(r["params"], r["param_errs"]))
        lines.append(f"| {r['model']} | {param_str} | {r['r_squared']:.4f} | {r['rss']:.6f} | {r['aic']:.2f} | {r['bic']:.2f} |")

    lines.extend(
        [
            "",
            "## Reading",
            f"Best-fitting model by AIC: **{best['model']}** (AIC={best['aic']:.2f})." if best else "No model fit succeeded.",
        ]
    )
    with open(os.path.join(REPORTS_DIR, "symbolic_stabilization_dose_response_model_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return results


if __name__ == "__main__":
    for r in run():
        print(r)
