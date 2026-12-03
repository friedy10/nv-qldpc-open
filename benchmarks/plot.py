"""Draws the README figures from benchmarks/results/*.json.

Run: python3 benchmarks/plot.py
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
FIGURES = os.path.join(HERE, "..", "docs", "figures")

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e6e5e0"
OURS = "#2a78d6"
REFERENCE = "#eb6834"
NAMES = {"ours": "nv-qldpc-open", "reference": "nv-qldpc-decoder (cudaq-qec)"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_SECONDARY, "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "xtick.color": INK_SECONDARY, "ytick.color": INK_SECONDARY,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False,
})


def titled(fig, title, subtitle):
    fig.text(0.02, 0.965, title, fontsize=13, fontweight="bold", va="top")
    fig.text(0.02, 0.9, subtitle, fontsize=9.5, color=INK_SECONDARY, va="top", linespacing=1.4)


def save(fig, name):
    os.makedirs(FIGURES, exist_ok=True)
    path = os.path.join(FIGURES, name)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("wrote", os.path.relpath(path))


def logical_error_rate():
    with open(os.path.join(RESULTS, "logical_error_rate.json")) as f:
        data = json.load(f)
    shots = data["shots"]
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    fig.subplots_adjust(left=0.11, right=0.97, top=0.78, bottom=0.2)
    decoders = []
    for point in data["points"]:
        if point["decoder"] not in decoders:
            decoders.append(point["decoder"])
    for decoder in decoders:
        points = [q for q in data["points"] if q["decoder"] == decoder]
        ps = [q["p"] for q in points]
        ours = [q["ours_failures"] / shots for q in points]
        ax.plot(ps, ours, color=OURS, linewidth=2, marker="o", markersize=5,
                solid_capstyle="round", zorder=3)
        if "reference_failures" in points[0]:
            ax.plot(ps, [q["reference_failures"] / shots for q in points], linestyle="none",
                    marker="o", markersize=11, markerfacecolor="none", markeredgecolor=REFERENCE,
                    markeredgewidth=1.8, zorder=4)
        # The curves fan out at low p, so that is where the labels fit.
        ax.annotate(decoder, (ps[0], ours[0]), xytext=(-13, 0), textcoords="offset points",
                    va="center", ha="right", fontsize=9.5, color=INK)
    ax.set_yscale("log")
    ax.set_xticks(sorted({q["p"] for q in data["points"]}))
    ax.set_xlim(0.019, 0.103)
    ax.set_ylim(5e-3, 1.0)
    ax.set_xlabel("physical error rate p")
    ax.set_ylabel("logical error rate")
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[
        Line2D([], [], color=OURS, linewidth=2, marker="o", markersize=5, label=NAMES["ours"]),
        Line2D([], [], linestyle="none", marker="o", markersize=11, markerfacecolor="none",
               markeredgecolor=REFERENCE, markeredgewidth=1.8, label=NAMES["reference"]),
    ], loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=9.5)
    titled(fig, "Same logical error rate as the reference decoder",
           f"{data['code']} code, independent Z errors, {shots:,} shots per point\n"
           f"min-sum BP (scale {data['scale_factor']}, {data['max_iterations']} iterations); "
           f"both decoders see the same shots")
    save(fig, "logical_error_rate.png")


def per_iteration(key, unit, scale, title, subtitle, name):
    with open(os.path.join(RESULTS, "speed.json")) as f:
        data = json.load(f)
    codes = []
    for row in data["rows"]:
        if row["code"] not in codes:
            codes.append(row["code"])
    labels = [c.replace("bivariate bicycle ", "BB ") for c in codes]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.3), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.76, bottom=0.2, wspace=0.08)
    width = 0.3
    top = max(r[key] for r in data["rows"]) * scale
    for ax, method in zip(axes, ("min_sum", "sum_product")):
        for offset, library, color in ((-0.5, "ours", OURS), (0.5, "reference", REFERENCE)):
            values = [next((r[key] * scale for r in data["rows"]
                            if r["code"] == c and r["method"] == method
                            and r["library"] == library), None) for c in codes]
            for i, v in enumerate(values):
                if v is None:
                    continue
                x = i + offset * (width + 0.03)
                ax.bar(x, v, width=width, color=color, zorder=3)
                ax.text(x, v + top * 0.015, f"{v:.2f}" if v < 1 else f"{v:.1f}", ha="center",
                        va="bottom", fontsize=9, color=INK)
        ax.set_xticks(range(len(codes)))
        ax.set_xticklabels(labels, fontsize=9.5)
        ax.set_xlim(-0.6, len(codes) - 0.4)
        ax.set_ylim(0, top * 1.12)
        ax.set_title(method.replace("_", "-"), fontsize=10.5, color=INK_SECONDARY, loc="left")
        ax.grid(axis="x", visible=False)
        ax.tick_params(length=0)
    axes[0].set_ylabel(f"{unit} per BP iteration")
    fig.legend(handles=[Patch(color=OURS, label=NAMES["ours"]),
                        Patch(color=REFERENCE, label=NAMES["reference"])],
               loc="lower center", ncol=2, fontsize=9.5, bbox_to_anchor=(0.5, 0.0))
    titled(fig, title, subtitle)
    save(fig, name)


def main():
    logical_error_rate()
    per_iteration("batch_per_iteration", "milliseconds", 1e3,
                  "GPU time per BP iteration, batch of 10,000 syndromes",
                  "Slope of decode time against iteration count, so fixed per-call overhead "
                  "is excluded. Lower is better.", "speed_batch.png")
    per_iteration("single_per_iteration", "microseconds", 1e6,
                  "GPU time per BP iteration, one syndrome at a time",
                  "Slope of median decode time against iteration count, so fixed per-call "
                  "overhead is excluded. Lower is better.", "speed_single.png")


if __name__ == "__main__":
    main()
