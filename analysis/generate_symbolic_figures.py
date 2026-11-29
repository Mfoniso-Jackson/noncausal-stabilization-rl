"""Generates docs/symbolic_stabilization_report.md's one figure, directly
from the already-committed, verified numbers in that report's own Results
section (Sections 7.2-7.5) -- no new data, nothing not already in a cited
report. Palette and mark specs match analysis/generate_figures.py (the
companion report's figure script): categorical slots 1 (blue) and 2
(orange), light surface, 2px lines, >=8px markers, thin bars n/a here,
legend for >=2 series, sparing direct labels, single axis.
"""
import os

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES_DIR = os.path.join(ROOT, "figures")

SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"
BLUE = "#2a78d6"
ORANGE = "#eb6834"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "text.color": INK_PRIMARY,
        "axes.edgecolor": BASELINE,
        "axes.labelcolor": INK_SECONDARY,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "axes.grid": True,
        "grid.color": GRIDLINE,
        "grid.linewidth": 1.0,
        "grid.linestyle": "-",
        "font.size": 11,
    }
)


def strip_spines(ax, keep=("left", "bottom")):
    for side, spine in ax.spines.items():
        spine.set_visible(side in keep)
        if side in keep:
            spine.set_color(BASELINE)
    ax.tick_params(length=0)


def figure_dose_response():
    true_x = [1, 2, 3]
    true_y = [0.1099, 0.0501, 0.0301]
    padded_x = [2, 3]
    padded_y = [0.0978, 0.0444]

    fig, ax = plt.subplots(figsize=(7.6, 5.0))

    # Decomposition staircase: true(N-1) -> padded(N) -> true(N), thin and muted.
    ax.plot([1, 2], [true_y[0], padded_y[0]], color=INK_MUTED, linewidth=1.2, linestyle=(0, (3, 2)), zorder=1)
    ax.plot([2, 2], [padded_y[0], true_y[1]], color=INK_MUTED, linewidth=1.2, linestyle=(0, (3, 2)), zorder=1)
    ax.plot([2, 3], [true_y[1], padded_y[1]], color=INK_MUTED, linewidth=1.2, linestyle=(0, (3, 2)), zorder=1)
    ax.plot([3, 3], [padded_y[1], true_y[2]], color=INK_MUTED, linewidth=1.2, linestyle=(0, (3, 2)), zorder=1)

    # Main dose-response line.
    ax.plot(true_x, true_y, color=BLUE, linewidth=2, zorder=2, label="true (all symbols valid)")
    for x, y in zip(true_x, true_y):
        ax.plot(x, y, marker="o", markersize=9, markeredgecolor=BLUE, markeredgewidth=1.5, markerfacecolor=BLUE, zorder=3)
        ax.text(x, y + 0.004, f"{y:.3f}", ha="center", va="bottom", fontsize=9.5, color=INK_SECONDARY, fontweight="bold")

    # Padded-control points (open markers).
    ax.scatter(padded_x, padded_y, s=90, facecolor=SURFACE, edgecolor=ORANGE, linewidth=2, zorder=3, label="padded control (shape only, no informative added symbol)")
    for x, y in zip(padded_x, padded_y):
        ax.text(x + 0.08, y, f"{y:.3f}", ha="left", va="center", fontsize=9.5, color=ORANGE)

    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["1\n(no competing symbol)", "2\n(one other valid symbol)", "3\n(two other valid symbols)"])
    ax.tick_params(axis="x", pad=10)
    ax.set_xlim(0.7, 3.5)
    ax.set_ylim(0, 0.125)
    ax.set_xlabel("number of concurrently-valid symbols (N)", labelpad=38)
    ax.set_ylabel("mean |proxy_dependence|\n(decorrelated symbol)")
    ax.set_title("Persistence shrinks as symbol count grows", loc="left", fontsize=12, color=INK_PRIMARY, pad=12)
    strip_spines(ax)
    ax.legend(frameon=False, loc="upper right", labelcolor=INK_SECONDARY, fontsize=9.5)
    fig.subplots_adjust(bottom=0.34, left=0.12, right=0.97, top=0.90)
    fig.text(0.02, 0.015, "Dashed segments decompose each step: true(N-1) to padded(N) is the shape-only\nsub-step; padded(N) to true(N) is the genuine-interference sub-step.", fontsize=8.5, color=INK_MUTED, ha="left")

    os.makedirs(FIGURES_DIR, exist_ok=True)
    path = os.path.join(FIGURES_DIR, "symbolic_dose_response.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    figure_dose_response()
