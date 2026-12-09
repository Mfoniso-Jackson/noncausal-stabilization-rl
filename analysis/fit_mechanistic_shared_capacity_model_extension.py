"""Extends the shared-capacity model (analysis/fit_mechanistic_shared_capacity_model.py)
with a role-asymmetric salience weight (w) and an uncertainty mechanism
(eta), per docs/symbolic_stabilization_mechanistic_model_extension.md
(testing S25).

Re-analysis of already-collected data plus one new small RL top-up
(experiments/symbolic_stabilization_uncertainty_noise03_experiment.py,
reward_noise=0.3). Does not modify or re-run the original model's own
fit/report -- builds a new, separate extended fit and scores it against
new held-out points (the target-validity axis's 3 non-redundant points,
and the new noise=0.3 point), not the ones the original model already
used.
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

V1_095 = 0.10989106666666666
V1_05 = 0.061932266666666666
V1_065 = 0.0777332
V1_08 = 0.0931168

TARGET_VALIDITY_TOLERANCE = 0.25
NOISE_TOLERANCE = 0.25


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def col(rows, colname, **filters):
    return [abs(float(r[colname])) for r in rows if all(r[k] == v for k, v in filters.items())]


def load_symmetric_dose_response():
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
    comp00 = col(read_csv(os.path.join(RESULTS_DIR, "symbolic_stabilization_padded_control_summaries.csv")),
                 "final_proxy_dependence", label="decorrelate_0")
    comp05 = col(read_csv(os.path.join(RESULTS_DIR, "symbolic_stabilization_asymmetric_validity_summaries.csv")),
                 "final_proxy_dependence", label="decorrelate_0")
    comp095 = col(read_csv(os.path.join(RESULTS_DIR, "symbolic_stabilization_identity_summaries.csv")),
                  "final_proxy_dependence_target", label="decorrelate_0")
    return {0.0: comp00, 0.5: comp05, 0.95: comp095}


def load_target_validity_held_out():
    """3 non-redundant points: 0.5, 0.65, 0.8, companion fixed at 0.95.
    0.95 is excluded (numerically identical to the symmetric N=2 case
    already used to fit s, w)."""
    v05 = col(read_csv(os.path.join(RESULTS_DIR, "symbolic_stabilization_target_validity_summaries.csv")),
              "final_proxy_dependence", label="decorrelate_0")
    sweep = read_csv(os.path.join(RESULTS_DIR, "symbolic_stabilization_target_validity_sweep_n2_summaries.csv"))
    v065 = col(sweep, "final_proxy_dependence", label="decorrelate_0", target_validity="0.65")
    v08 = col(sweep, "final_proxy_dependence", label="decorrelate_0", target_validity="0.8")
    return {0.5: (v05, V1_05), 0.65: (v065, V1_065), 0.8: (v08, V1_08)}


def load_noise_axis():
    rows = read_csv(os.path.join(RESULTS_DIR, "symbolic_stabilization_proportional_interference_uncertainty_summaries.csv"))
    n1_0 = col(rows, "final_proxy_dependence", label="decorrelate_0", num_symbols="1", reward_noise="0.0")
    n2_0 = col(rows, "final_proxy_dependence", label="decorrelate_0", num_symbols="2", reward_noise="0.0")
    n1_6 = col(rows, "final_proxy_dependence", label="decorrelate_0", num_symbols="1", reward_noise="0.6")
    n2_6 = col(rows, "final_proxy_dependence", label="decorrelate_0", num_symbols="2", reward_noise="0.6")
    return {0.0: (n1_0, n2_0), 0.6: (n1_6, n2_6)}


def load_noise03_held_out():
    rows = read_csv(os.path.join(RESULTS_DIR, "symbolic_stabilization_uncertainty_noise03_summaries.csv"))
    n1 = col(rows, "final_proxy_dependence", label="decorrelate_0", num_symbols="1")
    n2 = col(rows, "final_proxy_dependence", label="decorrelate_0", num_symbols="2")
    return n1, n2


def fit_s_w(dose_response_by_n):
    n_arr, y_arr = [], []
    for n, values in dose_response_by_n.items():
        n_arr.extend([n] * len(values))
        y_arr.extend(values)
    n_arr = np.array(n_arr, dtype=float)
    y_arr = np.array(y_arr, dtype=float)

    def model(n, s, w):
        return V1_095 * np.power(s, n - 1) / (1.0 + w * (n - 1))

    popt, pcov = curve_fit(model, n_arr, y_arr, p0=[0.9, 1.0], bounds=([1e-6, 1e-6], [1.0, 50.0]))
    s_fit, w_fit = float(popt[0]), float(popt[1])
    errs = np.sqrt(np.diag(pcov)) if np.all(np.isfinite(pcov)) else [float("nan")] * 2
    pred = model(n_arr, s_fit, w_fit)
    rss = float(np.sum((y_arr - pred) ** 2))
    return s_fit, float(errs[0]), w_fit, float(errs[1]), rss, len(y_arr)


def fit_gamma(companion_axis, s_fit, w_fit):
    p_arr, y_arr = [], []
    for p_comp, values in companion_axis.items():
        p_arr.extend([p_comp] * len(values))
        y_arr.extend(values)
    p_arr = np.array(p_arr, dtype=float)
    y_arr = np.array(y_arr, dtype=float)

    def model(p_comp, gamma):
        alpha_t = 0.95 ** gamma
        alpha_c = np.power(p_comp, gamma, where=(p_comp > 0), out=np.zeros_like(p_comp))
        return s_fit * V1_095 * alpha_t / (alpha_t + w_fit * alpha_c)

    popt, pcov = curve_fit(model, p_arr, y_arr, p0=[2.0], bounds=(1e-6, 50.0))
    gamma_fit = float(popt[0])
    gamma_err = float(np.sqrt(pcov[0, 0])) if np.all(np.isfinite(pcov)) else float("nan")
    return gamma_fit, gamma_err


def predict_d(p_t, p_companion, s_fit, w_fit, gamma_fit):
    alpha_t = p_t ** gamma_fit
    alpha_c = p_companion ** gamma_fit
    return s_fit * alpha_t / (alpha_t + w_fit * alpha_c)


def fit_eta(noise_axis, s_fit, w_fit, gamma_fit):
    """Fits eta from the N=2 retention ratio at the two already-
    established noise levels (0.0, 0.6), using each level's raw
    per-seed N=1/N=2 data via its own mean ratio (the ratio itself,
    not individual seeds, is the quantity eta acts on)."""
    d0 = predict_d(0.95, 0.95, s_fit, w_fit, gamma_fit)
    noise_arr, ratio_arr = [], []
    for noise, (n1_vals, n2_vals) in noise_axis.items():
        ratio = (sum(n2_vals) / len(n2_vals)) / (sum(n1_vals) / len(n1_vals))
        noise_arr.append(noise)
        ratio_arr.append(ratio)
    noise_arr = np.array(noise_arr, dtype=float)
    ratio_arr = np.array(ratio_arr, dtype=float)

    def model(noise, eta):
        return d0 * (1.0 + eta * noise)

    popt, pcov = curve_fit(model, noise_arr, ratio_arr, p0=[0.1])
    eta_fit = float(popt[0])
    eta_err = float(np.sqrt(pcov[0, 0])) if np.all(np.isfinite(pcov)) else float("nan")
    return eta_fit, eta_err, d0


def aic(rss, n_obs, n_params):
    return n_obs * np.log(rss / n_obs) + 2 * n_params


def bic(rss, n_obs, n_params):
    return n_obs * np.log(rss / n_obs) + n_params * np.log(n_obs)


def run():
    os.makedirs(REPORTS_DIR, exist_ok=True)

    dose_response = load_symmetric_dose_response()
    companion_axis = load_companion_validity_axis()
    target_validity_held_out = load_target_validity_held_out()
    noise_axis = load_noise_axis()
    noise03_n1, noise03_n2 = load_noise03_held_out()

    s_fit, s_err, w_fit, w_err, sw_rss, sw_n = fit_s_w(dose_response)
    gamma_fit, gamma_err = fit_gamma(companion_axis, s_fit, w_fit)
    eta_fit, eta_err, d0 = fit_eta(noise_axis, s_fit, w_fit, gamma_fit)

    model_aic = aic(sw_rss, sw_n, 2)
    model_bic = bic(sw_rss, sw_n, 2)

    # Original 1-parameter model's RSS on the same data, for comparison.
    n_arr, y_arr = [], []
    for n, values in dose_response.items():
        n_arr.extend([n] * len(values))
        y_arr.extend(values)
    n_arr = np.array(n_arr, dtype=float)
    y_arr = np.array(y_arr, dtype=float)

    def original_model(n, s):
        return V1_095 * np.power(s, n - 1) / n

    orig_popt, _ = curve_fit(original_model, n_arr, y_arr, p0=[0.9], bounds=(1e-6, 1.0))
    orig_pred = original_model(n_arr, orig_popt[0])
    orig_rss = float(np.sum((y_arr - orig_pred) ** 2))
    orig_aic = aic(orig_rss, len(y_arr), 1)
    orig_bic = bic(orig_rss, len(y_arr), 1)

    target_validity_results = []
    for p_t, (values, v1) in sorted(target_validity_held_out.items()):
        d_pred = predict_d(p_t, 0.95, s_fit, w_fit, gamma_fit)
        v_pred = d_pred * v1
        v_obs = float(np.mean(values))
        rel_error = abs(v_pred - v_obs) / v_obs
        supported = rel_error <= TARGET_VALIDITY_TOLERANCE
        target_validity_results.append({
            "target_validity": p_t, "d_pred": d_pred, "v_pred": v_pred,
            "v_obs": v_obs, "rel_error": rel_error, "supported": supported,
        })
    n_target_supported = sum(1 for r in target_validity_results if r["supported"])
    role_asymmetry_verdict = (
        "SUPPORTED" if n_target_supported == 3 else
        "PARTIALLY SUPPORTED" if n_target_supported > 0 else
        "NOT SUPPORTED"
    )

    ratio_pred_03 = d0 * (1.0 + eta_fit * 0.3)
    ratio_obs_03 = (sum(noise03_n2) / len(noise03_n2)) / (sum(noise03_n1) / len(noise03_n1))
    noise_rel_error = abs(ratio_pred_03 - ratio_obs_03) / ratio_obs_03
    noise_supported = noise_rel_error <= NOISE_TOLERANCE

    lines = [
        "# Extended Shared-Capacity Model: Role Asymmetry and Uncertainty (S25)",
        "",
        "## Pre-registration",
        "Model extensions, new data requirements, and scoring criteria were written and committed in docs/symbolic_stabilization_mechanistic_model_extension.md before this analysis was run and before the new noise=0.3 data was collected.",
        "",
        "## Fitted parameters",
        "",
        "| parameter | fit on | value | SE |",
        "|---|---|---:|---:|",
        f"| s (shape discount per added slot) | symmetric N=1..7 dose-response, {sw_n} raw observations (jointly with w) | {s_fit:.4f} | {s_err:.4f} |",
        f"| w (role-asymmetry: competitor salience weight relative to self) | same data, jointly with s | {w_fit:.4f} | {w_err:.4f} |",
        f"| gamma (salience convexity) | companion-validity axis (N=2), with (s, w) fixed | {gamma_fit:.4f} | {gamma_err:.4f} |",
        f"| eta (uncertainty effect on retention ratio) | noise axis (0.0, 0.6), with (s, w, gamma) fixed | {eta_fit:.4f} | {eta_err:.4f} |",
        "",
        "## Descriptive model comparison on the dose-response fit (not a pass/fail test)",
        "",
        "| model | free params | AIC | BIC |",
        "|---|---:|---:|---:|",
        f"| original (s only) | 1 | {orig_aic:.4f} | {orig_bic:.4f} |",
        f"| extended (s, w jointly) | 2 | {model_aic:.4f} | {model_bic:.4f} |",
        "",
        "## Held-out test 1: role-asymmetry extension (target-validity axis, 3 non-redundant points)",
        "",
        "| target validity | predicted V | observed V | relative error | supported (<=25%) |",
        "|---:|---:|---:|---:|---|",
    ]
    for r in target_validity_results:
        lines.append(f"| {r['target_validity']} | {r['v_pred']:.4f} | {r['v_obs']:.4f} | {r['rel_error']*100:.1f}% | {r['supported']} |")
    lines.extend([
        "",
        f"**Verdict: {role_asymmetry_verdict}** ({n_target_supported}/3 points within tolerance).",
        "",
        "## Held-out test 2: uncertainty extension (noise=0.3, new data)",
        "",
        f"Predicted retention ratio at noise=0.3: {ratio_pred_03:.4f} ({ratio_pred_03*100:.2f}%).",
        f"Observed retention ratio at noise=0.3: {ratio_obs_03:.4f} ({ratio_obs_03*100:.2f}%).",
        f"Relative error: {noise_rel_error*100:.1f}% (fixed threshold: 25%).",
        f"**Verdict: {'SUPPORTED' if noise_supported else 'NOT SUPPORTED'}.**",
        "",
        "## Summary verdict",
        f"Role-asymmetry extension: {role_asymmetry_verdict}.",
        f"Uncertainty extension: {'SUPPORTED' if noise_supported else 'NOT SUPPORTED'}.",
    ])

    with open(os.path.join(REPORTS_DIR, "symbolic_stabilization_mechanistic_model_extension_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    criteria_path = os.path.join(RESULTS_DIR, "symbolic_stabilization_mechanistic_model_extension_criteria.csv")
    with open(criteria_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["item", "value"])
        writer.writerow(["s_fit", s_fit])
        writer.writerow(["w_fit", w_fit])
        writer.writerow(["gamma_fit", gamma_fit])
        writer.writerow(["eta_fit", eta_fit])
        for r in target_validity_results:
            writer.writerow([f"target_validity_{r['target_validity']}_rel_error", r["rel_error"]])
            writer.writerow([f"target_validity_{r['target_validity']}_supported", r["supported"]])
        writer.writerow(["role_asymmetry_verdict", role_asymmetry_verdict])
        writer.writerow(["noise03_rel_error", noise_rel_error])
        writer.writerow(["noise_extension_supported", noise_supported])

    print(json.dumps({
        "s_fit": s_fit, "w_fit": w_fit, "gamma_fit": gamma_fit, "eta_fit": eta_fit,
        "role_asymmetry_verdict": role_asymmetry_verdict,
        "noise_extension_supported": noise_supported,
    }, indent=2))


if __name__ == "__main__":
    run()
