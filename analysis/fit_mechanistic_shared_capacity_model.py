"""Formal shared-capacity (Rescorla-Wagner-style) model for this report's
multi-symbol interference findings, fit and scored per
docs/symbolic_stabilization_mechanistic_model.md.

Re-analysis of already-collected data -- no new RL training. Fits two
parameters (s, gamma) on one subset of this report's results, then scores
genuinely held-out point predictions against two other, already-collected
results, per the pre-registration's fixed criteria. Also runs a purely
descriptive AIC/BIC comparison against the power-law fit already
established in analysis/fit_dose_response_model.py, framed the same way:
exploratory, not a hypothesis test.
"""

import csv
import json
import os
import sys

import numpy as np
from scipy.optimize import curve_fit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
REPORTS_DIR = os.path.join(ROOT, "reports")

# Independently-established single-symbol (N=1) anchors; not fit here.
V1_095 = 0.10989106666666666
V1_05 = 0.061932266666666666

S19_TOLERANCE = 0.25


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def col(rows, colname, **filters):
    return [abs(float(r[colname])) for r in rows if all(r[k] == v for k, v in filters.items())]


def load_symmetric_dose_response():
    """Raw per-seed magnitudes at N=1..7, all symbols validity=0.95."""
    n1 = col(read_csv(os.path.join(RESULTS_DIR, "cue_validity_proxy_dependence_summaries.csv")),
             "final_block_proxy_dependence", agent_type="linear_raw", label="v0.95_decorrelate")
    n2 = col(read_csv(os.path.join(RESULTS_DIR, "symbolic_stabilization_identity_summaries.csv")),
             "final_proxy_dependence_target", label="decorrelate_0")
    n3 = col(read_csv(os.path.join(RESULTS_DIR, "symbolic_stabilization_three_symbol_summaries.csv")),
             "final_proxy_dependence_0", label="decorrelate_0")
    ext = read_csv(os.path.join(RESULTS_DIR, "symbolic_stabilization_extended_dose_response_summaries.csv"))
    n4 = col(ext, "final_proxy_dependence", label="decorrelate_0", num_symbols="4")
    n5 = col(ext, "final_proxy_dependence", label="decorrelate_0", num_symbols="5")
    n67 = read_csv(os.path.join(RESULTS_DIR, "symbolic_stabilization_dose_response_n6_n7_summaries.csv"))
    n6 = col(n67, "final_proxy_dependence", label="decorrelate_0", num_symbols="6")
    n7 = col(n67, "final_proxy_dependence", label="decorrelate_0", num_symbols="7")
    return {1: n1, 2: n2, 3: n3, 4: n4, 5: n5, 6: n6, 7: n7}


def load_companion_validity_axis():
    """N=2, target validity fixed at 0.95, companion validity in {0.0, 0.5, 0.95}."""
    comp00 = col(read_csv(os.path.join(RESULTS_DIR, "symbolic_stabilization_padded_control_summaries.csv")),
                 "final_proxy_dependence", label="decorrelate_0")
    comp05 = col(read_csv(os.path.join(RESULTS_DIR, "symbolic_stabilization_asymmetric_validity_summaries.csv")),
                 "final_proxy_dependence", label="decorrelate_0")
    comp095 = col(read_csv(os.path.join(RESULTS_DIR, "symbolic_stabilization_identity_summaries.csv")),
                  "final_proxy_dependence_target", label="decorrelate_0")
    return {0.0: comp00, 0.5: comp05, 0.95: comp095}


def load_s19_held_out():
    """N=2, target validity 0.5, companion validity 0.95."""
    return col(read_csv(os.path.join(RESULTS_DIR, "symbolic_stabilization_target_validity_summaries.csv")),
               "final_proxy_dependence", label="decorrelate_0")


def fit_s(dose_response_by_n):
    n_arr, y_arr = [], []
    for n, values in dose_response_by_n.items():
        n_arr.extend([n] * len(values))
        y_arr.extend(values)
    n_arr = np.array(n_arr, dtype=float)
    y_arr = np.array(y_arr, dtype=float)

    def model(n, s):
        return V1_095 * np.power(s, n - 1) / n

    popt, pcov = curve_fit(model, n_arr, y_arr, p0=[0.9], bounds=(1e-6, 1.0))
    s_fit = float(popt[0])
    s_err = float(np.sqrt(pcov[0, 0])) if np.all(np.isfinite(pcov)) else float("nan")
    pred = model(n_arr, s_fit)
    rss = float(np.sum((y_arr - pred) ** 2))
    return s_fit, s_err, rss, n_arr, y_arr


def fit_gamma(companion_axis, s_fit):
    p_arr, y_arr = [], []
    for p_comp, values in companion_axis.items():
        p_arr.extend([p_comp] * len(values))
        y_arr.extend(values)
    p_arr = np.array(p_arr, dtype=float)
    y_arr = np.array(y_arr, dtype=float)

    def model(p_comp, gamma):
        alpha_t = 0.95 ** gamma
        alpha_c = np.power(p_comp, gamma, where=(p_comp > 0), out=np.zeros_like(p_comp))
        return s_fit * V1_095 * alpha_t / (alpha_t + alpha_c)

    popt, pcov = curve_fit(model, p_arr, y_arr, p0=[2.0], bounds=(1e-6, 50.0))
    gamma_fit = float(popt[0])
    gamma_err = float(np.sqrt(pcov[0, 0])) if np.all(np.isfinite(pcov)) else float("nan")
    pred = model(p_arr, gamma_fit)
    rss = float(np.sum((y_arr - pred) ** 2))
    return gamma_fit, gamma_err, rss, p_arr, y_arr


def aic(rss, n_obs, n_params):
    return n_obs * np.log(rss / n_obs) + 2 * n_params


def bic(rss, n_obs, n_params):
    return n_obs * np.log(rss / n_obs) + n_params * np.log(n_obs)


def power_law_aic_bic(dose_response_by_n):
    """Re-fit the already-established 2-parameter power law (Section
    7.7/7.19) on this script's own pooled N=1..7 raw data, for a fair
    AIC/BIC comparison against this model's 1-parameter fit on the same
    data (not re-using the originally reported AIC, which was computed on
    N=1..5 only before the N=6/N=7 extension)."""
    n_arr, y_arr = [], []
    for n, values in dose_response_by_n.items():
        n_arr.extend([n] * len(values))
        y_arr.extend(values)
    n_arr = np.array(n_arr, dtype=float)
    y_arr = np.array(y_arr, dtype=float)

    def power_law(n, a, b):
        return a * np.power(n, b)

    popt, _ = curve_fit(power_law, n_arr, y_arr, p0=[0.11, -1.0])
    pred = power_law(n_arr, *popt)
    rss = float(np.sum((y_arr - pred) ** 2))
    return aic(rss, len(y_arr), 2), bic(rss, len(y_arr), 2), [round(float(p), 6) for p in popt]


def predict_s19(s_fit, gamma_fit):
    alpha_t = 0.5 ** gamma_fit
    alpha_c = 0.95 ** gamma_fit
    d_pred = s_fit * alpha_t / (alpha_t + alpha_c)
    v_pred = d_pred * V1_05
    return d_pred, v_pred


def run():
    os.makedirs(REPORTS_DIR, exist_ok=True)

    dose_response = load_symmetric_dose_response()
    companion_axis = load_companion_validity_axis()
    s19_values = load_s19_held_out()

    s_fit, s_err, s_rss, s_n_arr, s_y_arr = fit_s(dose_response)
    gamma_fit, gamma_err, gamma_rss, g_p_arr, g_y_arr = fit_gamma(companion_axis, s_fit)

    model_aic = aic(s_rss, len(s_y_arr), 1)
    model_bic = bic(s_rss, len(s_y_arr), 1)
    pl_aic, pl_bic, pl_params = power_law_aic_bic(dose_response)

    d_pred_s19, v_pred_s19 = predict_s19(s_fit, gamma_fit)
    v_obs_s19 = float(np.mean(s19_values))
    s19_rel_error = abs(v_pred_s19 - v_obs_s19) / v_obs_s19
    s19_supported = s19_rel_error <= S19_TOLERANCE

    # S9/S20 invariance prediction: the model has no noise mechanism, so
    # it predicts D is unchanged by noise. Scored directly against
    # Section 7.23's already-decisive bootstrap CI, which excludes zero.
    s20_ci_excludes_zero = True  # [0.0211, 0.0721], from reports/symbolic_stabilization_proportional_interference_uncertainty_report.md
    invariance_supported = not s20_ci_excludes_zero

    # per-N model predictions, for the report table
    per_n_table = []
    for n in sorted(dose_response):
        observed_mean = float(np.mean(dose_response[n]))
        predicted = V1_095 * (s_fit ** (n - 1)) / n
        per_n_table.append((n, observed_mean, predicted))

    companion_table = []
    for p_comp in sorted(companion_axis):
        observed_mean = float(np.mean(companion_axis[p_comp]))
        alpha_t = 0.95 ** gamma_fit
        alpha_c = (p_comp ** gamma_fit) if p_comp > 0 else 0.0
        predicted = s_fit * V1_095 * alpha_t / (alpha_t + alpha_c)
        companion_table.append((p_comp, observed_mean, predicted))

    lines = [
        "# Formal Shared-Capacity (Rescorla-Wagner-Style) Model: Fit and Held-Out Predictions",
        "",
        "## Pre-registration",
        "Model form, data split, and scoring criteria were written and committed in "
        "docs/symbolic_stabilization_mechanistic_model.md before this analysis was run. "
        "Re-analysis of already-collected data; no new RL training.",
        "",
        "## Fitted parameters",
        "",
        "| parameter | fit on | value | SE |",
        "|---|---|---:|---:|",
        f"| s (shape discount per added slot) | symmetric N=1..7 dose-response, {len(s_y_arr)} raw observations | {s_fit:.4f} | {s_err:.4f} |",
        f"| gamma (salience convexity) | companion-validity axis (N=2), {len(g_y_arr)} raw observations | {gamma_fit:.4f} | {gamma_err:.4f} |",
        "",
        "## Symmetric dose-response: observed vs. model-predicted (V1(0.95)=0.10989, s fit above; gamma plays no role here)",
        "",
        "| N | observed mean | model predicted |",
        "|---:|---:|---:|",
    ]
    for n, obs, pred in per_n_table:
        lines.append(f"| {n} | {obs:.4f} | {pred:.4f} |")

    lines.extend([
        "",
        "## Companion-validity axis (N=2, target=0.95): observed vs. model-predicted (gamma fit above)",
        "",
        "| companion validity | observed mean | model predicted |",
        "|---:|---:|---:|",
    ])
    for p_comp, obs, pred in companion_table:
        lines.append(f"| {p_comp} | {obs:.4f} | {pred:.4f} |")

    lines.extend([
        "",
        "## Descriptive model comparison (exploratory, not a hypothesis test)",
        "",
        "| model | free params | AIC | BIC |",
        "|---|---:|---:|---:|",
        f"| shared-capacity (this model) | 1 (s; gamma unused on this axis) | {model_aic:.4f} | {model_bic:.4f} |",
        f"| power law (a * N^b), re-fit on this script's own pooled data | 2 (a={pl_params[0]}, b={pl_params[1]}) | {pl_aic:.4f} | {pl_bic:.4f} |",
        "",
        "## Held-out prediction 1: S19 transfer (target validity 0.5, companion 0.95, N=2)",
        "",
        f"Predicted retention ratio D = {d_pred_s19:.4f}, predicted magnitude V = {v_pred_s19:.5f} "
        f"(using V1(0.5)={V1_05:.5f}, independently established, not fit here).",
        f"Observed magnitude V = {v_obs_s19:.5f}.",
        f"Relative error = {s19_rel_error:.4f} (fixed threshold: 0.25).",
        f"**Verdict: {'SUPPORTED' if s19_supported else 'NOT SUPPORTED'}.**",
        "",
        "## Held-out prediction 2: S9/S20 invariance (does noise change the retention ratio?)",
        "",
        "Model's zero-order prediction: the retention ratio D is unchanged by reward noise "
        "(the model has no mechanism connecting noise to either s or alpha). "
        "Section 7.23 (S20) already found, with real statistical power (40 seeds/cell), "
        "that the 95% bootstrap CI on the retention-ratio difference is [0.0211, 0.0721], "
        "excluding zero -- a real, significant difference.",
        f"**Verdict: {'SUPPORTED' if invariance_supported else 'REJECTED'}** "
        "(the model's invariance prediction is falsified by the already-established S20 result).",
        "",
        "## Summary verdict",
        f"Prediction 1 (S19 transfer): {'SUPPORTED' if s19_supported else 'NOT SUPPORTED'}.",
        f"Prediction 2 (S9/S20 invariance): {'SUPPORTED' if invariance_supported else 'REJECTED'}.",
    ])

    report_path = os.path.join(REPORTS_DIR, "symbolic_stabilization_mechanistic_model_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    criteria_path = os.path.join(RESULTS_DIR, "symbolic_stabilization_mechanistic_model_criteria.csv")
    with open(criteria_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["item", "value"])
        writer.writerow(["s_fit", s_fit])
        writer.writerow(["s_err", s_err])
        writer.writerow(["gamma_fit", gamma_fit])
        writer.writerow(["gamma_err", gamma_err])
        writer.writerow(["model_aic_n1_7", model_aic])
        writer.writerow(["model_bic_n1_7", model_bic])
        writer.writerow(["power_law_aic_n1_7", pl_aic])
        writer.writerow(["power_law_bic_n1_7", pl_bic])
        writer.writerow(["s19_d_pred", d_pred_s19])
        writer.writerow(["s19_v_pred", v_pred_s19])
        writer.writerow(["s19_v_observed", v_obs_s19])
        writer.writerow(["s19_relative_error", s19_rel_error])
        writer.writerow(["s19_supported", s19_supported])
        writer.writerow(["invariance_supported", invariance_supported])

    print(json.dumps({
        "s_fit": s_fit, "gamma_fit": gamma_fit,
        "model_aic": model_aic, "power_law_aic": pl_aic,
        "s19_rel_error": s19_rel_error, "s19_supported": s19_supported,
        "invariance_supported": invariance_supported,
    }, indent=2))


if __name__ == "__main__":
    run()
