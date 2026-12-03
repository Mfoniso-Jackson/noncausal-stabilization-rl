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


AQUA = "#00957c"


def figure_architecture_optimizer():
    """Figure 2: retention ratio (N2/N1) across every architecture and
    optimizer condition tested in Sections 7.11-7.18, directly from the
    already-committed numbers cited in those sections and in Section 7.14's
    cross-architecture synthesis. Three groups, by what varies: Adam-trained
    architectures (7.11, 7.12, 7.14), the hidden-depth ablation (7.15, same
    Adam/replay/target-network machinery, only depth varies), and the
    optimizer-isolation chain on the identical linear architecture (7.16,
    7.17, 7.18). `linear_raw` itself (7.2) is a dashed reference line, not a
    bar, since every comparison in the text is made against it."""

    groups = [
        (
            "architecture (Adam, varying representation)",
            BLUE,
            [
                ("neural_raw (7.11)", 0.1988),
                ("recurrent_gru (7.12)", 0.2019),
                ("independent experts (7.14)", 0.2646),
            ],
        ),
        (
            "hidden-layer depth (Adam, varying depth only)",
            ORANGE,
            [
                ("depth=0, linear (7.15)", 0.1670),
                ("depth=1 (7.15)", 0.2239),
                ("depth=2, =neural_raw (7.15)", 0.1988),
            ],
        ),
        (
            "optimizer isolation (linear architecture, varying optimizer)",
            AQUA,
            [
                ("Adam, lr=0.015 uncalibrated (7.16)", 0.3654),
                ("Adam, lr=0.0003 calibrated (7.16)", 0.3691),
                ("SGD, momentum=0 (7.17)", 0.4710),
                ("SGD, momentum=0.5 (7.18)", 0.4027),
                ("SGD, momentum=0.9 (7.18)", 0.4710),
            ],
        ),
    ]
    reference = 0.4557  # linear_raw, Section 7.2

    labels, values, colors = [], [], []
    for _, color, rows in groups:
        for label, value in rows:
            labels.append(label)
            values.append(value)
            colors.append(color)

    n = len(labels)
    y = list(range(n, 0, -1))  # first row at top

    fig, ax = plt.subplots(figsize=(9.6, 7.0))

    ax.axvline(reference, color=INK_MUTED, linewidth=1.5, linestyle=(0, (3, 2)), zorder=1)
    ax.text(reference - 0.012, n + 0.9, f"linear_raw (reference): {reference:.1%}", fontsize=9.5, color=INK_SECONDARY, ha="right", va="bottom")

    bars = ax.barh(y, values, height=0.6, color=colors, zorder=2)
    for yi, v in zip(y, values):
        ax.text(v + 0.008, yi, f"{v:.1%}", va="center", ha="left", fontsize=9.5, color=INK_SECONDARY, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_xlim(0, 0.56)
    ax.set_ylim(0.3, n + 1.5)
    ax.set_xlabel("N1-to-N2 retention ratio (higher = less capacity-sharing interference)")
    ax.set_title("It's the optimizer, not the architecture", loc="left", fontsize=13, color=INK_PRIMARY, pad=14)
    strip_spines(ax)
    ax.tick_params(axis="y", pad=6)
    ax.grid(axis="y", visible=False)

    from matplotlib.patches import Patch

    legend_handles = [Patch(facecolor=color, label=name) for name, color, _ in groups]
    fig.legend(handles=legend_handles, frameon=False, loc="center", bbox_to_anchor=(0.60, 0.195), labelcolor=INK_SECONDARY, fontsize=8.8, ncol=1)

    fig.subplots_adjust(left=0.30, right=0.97, top=0.92, bottom=0.33)
    fig.text(0.02, 0.025, "Three representational/depth explanations (top two groups) all cluster well below linear_raw; only properly-calibrated,\nmomentum-free SGD (bottom group) closes the gap. Every bar except the reference line uses Adam's or SGD's replay/target-\nnetwork loop, not linear_raw's hand-written delta rule.", fontsize=7.8, color=INK_MUTED, ha="left")

    os.makedirs(FIGURES_DIR, exist_ok=True)
    path = os.path.join(FIGURES_DIR, "architecture_optimizer_retention.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    figure_dose_response()
    figure_architecture_optimizer()
