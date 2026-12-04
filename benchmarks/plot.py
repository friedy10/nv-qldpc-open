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


def circuit_level():
    path = os.path.join(RESULTS, "circuit_level.json")
    if not os.path.exists(path):
        return
    with open(path) as f:
        data = json.load(f)
    rows = [r for r in data["rows"] if r["decoder"].startswith("BP + OSD-CS")]
    decoder = rows[0]["decoder"]
    codes = []
    for r in rows:
        if r["code"] not in codes:
            codes.append(r["code"])

    fig, axes = plt.subplots(1, len(codes), figsize=(2.3 * len(codes) + 0.6, 3.9), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.72, bottom=0.25, wspace=0.12)
    floor = min(r["ours_failures"] / r["shots"] for r in rows if r["ours_failures"]) / 2
    for ax, code in zip(axes, codes):
        points = [r for r in rows if r["code"] == code]
        ps = [r["p"] for r in points if r["ours_failures"]]
        ax.plot(ps, [r["ours_failures"] / r["shots"] for r in points if r["ours_failures"]],
                color=OURS, linewidth=2, marker="o", markersize=5, zorder=3)
        ref = [r for r in points if r.get("reference_failures")]
        ax.plot([r["p"] for r in ref], [r["reference_failures"] / r["shots"] for r in ref],
                linestyle="none", marker="o", markersize=11, markerfacecolor="none",
                markeredgecolor=REFERENCE, markeredgewidth=1.8, zorder=4)
        ax.set_yscale("log")
        ax.set_xscale("log")
        ax.set_ylim(floor, 1.0)
        ticks = sorted({r["p"] for r in rows})
        ax.set_xlim(ticks[0] / 1.4, ticks[-1] * 1.4)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks], fontsize=8.5, rotation=45)
        ax.minorticks_off()
        ax.set_title(code.replace("BB ", "bicycle "), fontsize=10, color=INK_SECONDARY, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("logical error rate (whole run)")
    fig.text(0.53, 0.07, "physical error rate p", ha="center", color=INK_SECONDARY)
    fig.legend(handles=[
        Line2D([], [], color=OURS, linewidth=2, marker="o", markersize=5, label=NAMES["ours"]),
        Line2D([], [], linestyle="none", marker="o", markersize=11, markerfacecolor="none",
               markeredgecolor=REFERENCE, markeredgewidth=1.8, label=NAMES["reference"]),
    ], loc="lower right", ncol=2, fontsize=9.5, bbox_to_anchor=(0.99, 0.0))
    titled(fig, f"Circuit-level noise: {decoder}",
           "Memory experiments simulated with Stim (d rounds for the surface code; 6 and 12 "
           "rounds for the bicycle codes),\ndecoded on the detector error model. Points with "
           "no failures are omitted. Both decoders see the same shots.")
    save(fig, "circuit_level.png")

    # End-to-end decode time per shot at one representative noise level.
    p = 0.001
    fig, ax = plt.subplots(figsize=(10.2, 4.4))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.74, bottom=0.22)
    picked = [r for r in data["rows"] if r["p"] == p and "reference_seconds" in r]
    if not picked:
        plt.close(fig)
        return
    width = 0.36
    top = max(max(r["ours_seconds"], r["reference_seconds"]) / r["shots"] for r in picked) * 1e3
    for i, r in enumerate(picked):
        for offset, key, color in ((-0.5, "ours_seconds", OURS), (0.5, "reference_seconds",
                                                                   REFERENCE)):
            v = r[key] / r["shots"] * 1e3
            x = i + offset * (width + 0.03)
            ax.bar(x, v, width=width, color=color, zorder=3)
            ax.text(x, v * 1.08, f"{v:.2g}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(range(len(picked)))
    ax.set_xticklabels([f"{r['code'].replace('surface ', '').replace('BB ', '')}\n"
                        f"{r['decoder'].replace('BP + ', '')}" for r in picked], fontsize=8)
    ax.set_yscale("log")
    ax.set_ylim(min(min(r["ours_seconds"], r["reference_seconds"]) / r["shots"]
                    for r in picked) * 1e3 / 2, top * 2.5)
    ax.set_ylabel("milliseconds per shot (log scale)")
    ax.grid(axis="x", visible=False)
    ax.tick_params(length=0)
    fig.legend(handles=[Patch(color=OURS, label=NAMES["ours"]),
                        Patch(color=REFERENCE, label=NAMES["reference"])],
               loc="lower center", ncol=2, fontsize=9.5, bbox_to_anchor=(0.5, 0.0))
    titled(fig, f"Circuit-level decode time per shot at p = {p}",
           "Whole decode_batch call including BP on the GPU, OSD on the CPU and Python "
           "conversion,\ndivided by shots. d=3/5/7 are surface codes. Lower is better.")
    save(fig, "circuit_level_time.png")


def realtime():
    """Streaming latency on Bring's code at the paper's decoder settings."""
    path = os.path.join(RESULTS, "realtime.json")
    if not os.path.exists(path):
        return
    with open(path) as f:
        data = json.load(f)
    p = 0.002
    panels = [r for r in (3, 9) if any(x["rounds"] == r and x["p"] == p for x in data["rows"])]
    if not panels or not data.get("reference"):
        return
    ours = "ours cuda" if "cuda" in data["devices"] else "ours cpu"
    fig, axes = plt.subplots(len(panels), 2, figsize=(10.4, 2.0 + 2.1 * len(panels)),
                             squeeze=False, sharex="col")
    fig.subplots_adjust(left=0.25, right=0.97, top=0.8, bottom=0.17, wspace=0.12, hspace=0.42)
    for row_i, rounds in enumerate(panels):
        rows = [x for x in data["rows"] if x["rounds"] == rounds and x["p"] == p]
        labels = [x["config"] for x in rows]
        y = list(range(len(rows)))[::-1]
        for col_i, (key, title) in enumerate((("median_us", "median"), ("p99_us", "99th percentile"))):
            ax = axes[row_i][col_i]
            a = [x["runs"][ours][key] / 1e3 for x in rows]
            b = [x["runs"]["reference"][key] / 1e3 for x in rows]
            for yi, ai, bi in zip(y, a, b):
                ax.plot([ai, bi], [yi, yi], color=GRID, linewidth=2, zorder=1)
                ax.text(max(ai, bi) * 1.25, yi, f"{bi / ai:.1f}×", va="center", fontsize=8.5,
                        color=INK_SECONDARY)
            ax.scatter(b, y, s=60, color=REFERENCE, zorder=3, edgecolors=SURFACE, linewidths=1.5)
            ax.scatter(a, y, s=60, color=OURS, zorder=4, edgecolors=SURFACE, linewidths=1.5)
            ax.set_xscale("log")
            ax.set_yticks(y)
            ax.set_yticklabels(labels if col_i == 0 else [], fontsize=8.5)
            ax.set_ylim(-0.6, len(rows) - 0.4)
            ax.grid(axis="y", visible=False)
            ax.tick_params(length=0)
            ax.set_title(f"{rounds} rounds ({rows[0]['detectors']} × {rows[0]['mechanisms']}): "
                         f"{title}", fontsize=10, color=INK_SECONDARY, loc="left")
    from matplotlib.ticker import FuncFormatter
    for ax in axes[-1]:
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo, hi * 2.2)
    for ax in axes.ravel():
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.minorticks_off()
    fig.text(0.61, 0.065, "milliseconds from the last measurement to the correction (log scale)",
             ha="center", color=INK_SECONDARY)
    fig.legend(handles=[
        Line2D([], [], linestyle="none", marker="o", markersize=8, color=OURS,
               label=f"{NAMES['ours']} (GPU)"),
        Line2D([], [], linestyle="none", marker="o", markersize=8, color=REFERENCE,
               label="CUDA-Q QEC 0.6 streaming + nv-qldpc-decoder"),
    ], loc="lower center", ncol=2, fontsize=9.5, bbox_to_anchor=(0.55, 0.0))
    shots = data["rows"][0]["shots"]
    titled(fig, "Streaming decode latency on Bring's code [[30,8,3]]",
           f"Memory experiment at p = {p}, {shots:,} shots, streamed one round at a time. "
           "Rows are the BP+OSD settings Quantinuum used on Helios\n"
           "(arXiv:2612.02257, Table VI). Factor = reference / ours. Lower is better.")
    save(fig, "realtime_latency.png")


def relay():
    """Relay-BP: agreement with the reference's own run-to-run variation, and speed."""
    path = os.path.join(RESULTS, "relay.json")
    if not os.path.exists(path):
        return
    with open(path) as f:
        data = json.load(f)
    rows = data["rows"]
    labels = [f"{r['code'].split(']]')[0]}]]\n{r['setting']}" for r in rows]
    y = list(range(len(rows)))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.3), sharey=True)
    fig.subplots_adjust(left=0.2, right=0.98, top=0.72, bottom=0.2, wspace=0.12)
    panels = [
        ("shots decoded differently (log scale)",
         [r["ours_vs_ref"] * 100 for r in rows], [r["ref_vs_ref"] * 100 for r in rows],
         "ours vs a reference run", "two reference runs", "{:.1f}%"),
        ("one syndrome: median ms (log scale)",
         [r["ours_single_us"][0] / 1e3 for r in rows], [r["ref_single_us"][0] / 1e3 for r in rows],
         None, None, "{:.2g}"),
        ("batch of 1,000: ms per shot (log scale)",
         [r["ours_batch_ms_per_shot"] for r in rows], [r["ref_batch_ms_per_shot"] for r in rows],
         None, None, "{:.2g}"),
    ]
    from matplotlib.ticker import FuncFormatter
    for ax, (title, a, b, la, lb, fmt) in zip(axes, panels):
        for yi, ai, bi in zip(y, a, b):
            ax.plot([ai, bi], [yi, yi], color=GRID, linewidth=2, zorder=1)
        # Reference as a ring, ours as a dot: both stay visible when they coincide.
        ax.scatter(b, y, s=150, facecolors="none", edgecolors=REFERENCE, linewidths=1.8, zorder=4)
        ax.scatter(a, y, s=45, color=OURS, zorder=3)
        ax.set_xscale("log")
        lo, hi = min(a + b), max(a + b)
        ax.set_xlim(lo / 2.2, hi * 2.2)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.minorticks_off()
        ax.set_title(title, fontsize=9.5, color=INK_SECONDARY, loc="left")
        ax.grid(axis="y", visible=False)
        ax.tick_params(length=0)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8.5)
    axes[0].set_ylim(-0.6, len(rows) - 0.4)
    fig.legend(handles=[
        Line2D([], [], linestyle="none", marker="o", markersize=7, color=OURS,
               label=f"{NAMES['ours']} (GPU)  /  left panel: ours vs a reference run"),
        Line2D([], [], linestyle="none", marker="o", markersize=12, markerfacecolor="none",
               markeredgecolor=REFERENCE, markeredgewidth=1.8,
               label="cudaq-qec 0.6 nv-qldpc-decoder  /  left panel: two reference runs"),
    ], loc="lower center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.55, 0.0))
    titled(fig, "Relay-BP: as accurate as the reference, as fast, and reproducible",
           f"Circuit-level noise, p = {data['p']}, {rows[0]['shots']:,} shots. The reference's "
           "Relay-BP is not reproducible, so agreement is judged against its own\nrun-to-run "
           "variation (left): ours differs from it no more than it differs from itself. "
           "Lower is better in the speed panels.")
    save(fig, "relay.png")


def _load(name):
    path = os.path.join(RESULTS, name + ".json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _speedup_rows():
    """(label, [reference time / our time, ...]) for each kind of comparison."""
    rows = []
    rt = _load("realtime")
    if rt and rt.get("reference"):
        ours = "ours cuda" if "cuda" in rt["devices"] else "ours cpu"
        rows.append(("Real-time decoding:\nmedian latency",
                     [x["runs"]["reference"]["median_us"] / x["runs"][ours]["median_us"] for x in rt["rows"]]))
        rows.append(("Real-time decoding:\n99th-percentile latency",
                     [x["runs"]["reference"]["p99_us"] / x["runs"][ours]["p99_us"] for x in rt["rows"]]))
    sp = _load("speed")
    if sp:
        by = {(r["code"], r["method"], r["library"]): r for r in sp["rows"]}
        keys = sorted({(r["code"], r["method"]) for r in sp["rows"]})
        rows.append(("BP on the GPU:\nbatches of 10,000",
                     [by[k + ("reference",)]["batch_per_iteration"] / by[k + ("ours",)]["batch_per_iteration"] for k in keys]))
        rows.append(("BP on the GPU:\none syndrome at a time",
                     [by[k + ("reference",)]["single_per_iteration"] / by[k + ("ours",)]["single_per_iteration"] for k in keys]))
    cl = _load("circuit_level")
    if cl:
        rows.append(("Circuit-level BP+OSD:\nend to end*",
                     [r["reference_seconds"] / r["ours_seconds"] for r in cl["rows"] if "reference_seconds" in r]))
    rl = _load("relay")
    if rl:
        rows.append(("Relay-BP:\nbatches of 1,000",
                     [r["ref_batch_ms_per_shot"] / r["ours_batch_ms_per_shot"] for r in rl["rows"]]))
        rows.append(("Relay-BP:\none syndrome",
                     [r["ref_single_us"][0] / r["ours_single_us"][0] for r in rl["rows"]]))
    return rows


def headline_speed():
    """One bar per kind of comparison: how many times faster than nv-qldpc-decoder."""
    import math
    rows = _speedup_rows()
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(9.6, 0.62 * len(rows) + 2.2))
    fig.subplots_adjust(left=0.27, right=0.86, top=1 - 1.25 / (0.62 * len(rows) + 2.2),
                        bottom=0.75 / (0.62 * len(rows) + 2.2))
    y = list(range(len(rows)))[::-1]
    for yi, (label, vals) in zip(y, rows):
        gm = math.exp(sum(math.log(v) for v in vals) / len(vals))
        lo, hi = min(vals), max(vals)
        ax.barh(yi, gm - 1 if gm >= 1 else gm - 1, left=1, height=0.56,
                color=OURS if gm >= 1 else REFERENCE, zorder=2)
        ax.plot([lo, hi], [yi, yi], color=INK_SECONDARY, linewidth=1.3, zorder=3)
        for x in (lo, hi):
            ax.plot([x, x], [yi - 0.12, yi + 0.12], color=INK_SECONDARY, linewidth=1.3, zorder=3)
        rng = f"{lo:.2g}–{hi:.2g}×" if len(vals) > 1 else ""
        ax.text(max(hi, gm) * 1.08, yi, f"{gm:.1f}×", va="center", fontsize=11,
                fontweight="bold", color=INK)
        ax.text(max(hi, gm) * 1.08, yi - 0.3, f"range {rng}, {len(vals)} cases", va="center",
                fontsize=8, color=INK_SECONDARY)
    ax.axvline(1, color=INK, linewidth=1.2, zorder=4)
    ax.text(0.97, len(rows) - 0.4, "same speed\nas NVIDIA", ha="right", va="bottom", fontsize=8.5,
            color=INK_SECONDARY)
    ax.set_xscale("log")
    ticks = [0.5, 1, 2, 5, 10, 20]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}×" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(0.45, 60)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.5)
    ax.set_ylim(-0.7, len(rows) - 0.1)
    ax.grid(axis="y", visible=False)
    ax.tick_params(length=0)
    ax.set_xlabel("times faster than NVIDIA's nv-qldpc-decoder (bar: geometric mean; line: range)")
    titled(fig, "How much faster than NVIDIA's decoder",
           "A30X GPU, cudaq-qec 0.6. Bars to the right of the line are faster. "
           "* measured before the latest GPU changes.")
    save(fig, "headline_speed.png")


def headline_accuracy():
    """Our failure count against the reference's, for every configuration compared."""
    pts = []
    cl = _load("circuit_level")
    if cl:
        pts += [(r["reference_failures"], r["ours_failures"]) for r in cl["rows"] if "reference_failures" in r]
    ler = _load("logical_error_rate")
    if ler:
        pts += [(q["reference_failures"], q["ours_failures"]) for q in ler["points"] if "reference_failures" in q]
    rt = _load("realtime")
    if rt and rt.get("reference"):
        ours = "ours cuda" if "cuda" in rt["devices"] else "ours cpu"
        pts += [(x["runs"]["reference"]["failures"], x["runs"][ours]["failures"]) for x in rt["rows"]]
    rl = _load("relay")
    if rl:
        pts += [(r["ref_failures"][0], r["ours_failures"]) for r in rl["rows"]]
    if not pts:
        return
    shown = [(a, b) for a, b in pts if a > 0 and b > 0]
    zeros = len(pts) - len(shown)
    fig, ax = plt.subplots(figsize=(6.2, 6.0))
    fig.subplots_adjust(left=0.15, right=0.96, top=0.82, bottom=0.12)
    lo, hi = 0.7, max(max(a, b) for a, b in shown) * 1.6
    ax.plot([lo, hi], [lo, hi], color=INK_SECONDARY, linewidth=1.2, zorder=1)
    ax.text(hi / 1.7, hi / 2.6, "same accuracy", rotation=45, ha="center", va="center",
            fontsize=9, color=INK_SECONDARY)
    ax.scatter([a for a, _ in shown], [b for _, b in shown], s=34, color=OURS, alpha=0.85,
               edgecolors=SURFACE, linewidths=0.8, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    from matplotlib.ticker import FuncFormatter
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.minorticks_off()
    ax.set_xlabel("logical failures with NVIDIA's decoder")
    ax.set_ylabel("logical failures with nv-qldpc-open")
    titled(fig, "Same accuracy as NVIDIA's decoder",
           f"Each dot is one configuration compared on the same shots ({len(pts)} in all;\n"
           f"{zeros} where both had zero failures are not shown). On the line = same result.")
    save(fig, "headline_accuracy.png")


def realtime_speedup():
    """Streaming latency on Bring's code as speed-up bars, one row per decoder setting."""
    rt = _load("realtime")
    if not rt or not rt.get("reference"):
        return
    ours = "ours cuda" if "cuda" in rt["devices"] else "ours cpu"
    p = 0.002
    groups = [r for r in (3, 9) if any(x["rounds"] == r and x["p"] == p for x in rt["rows"])]
    fig, axes = plt.subplots(1, len(groups), figsize=(5.0 * len(groups) + 1.6, 4.4), sharey=True,
                             squeeze=False)
    axes = axes[0]
    fig.subplots_adjust(left=0.2, right=0.97, top=0.76, bottom=0.2, wspace=0.08)
    for ax, rounds in zip(axes, groups):
        rows = [x for x in rt["rows"] if x["rounds"] == rounds and x["p"] == p]
        y = list(range(len(rows)))[::-1]
        med = [x["runs"]["reference"]["median_us"] / x["runs"][ours]["median_us"] for x in rows]
        p99 = [x["runs"]["reference"]["p99_us"] / x["runs"][ours]["p99_us"] for x in rows]
        h = 0.36
        ax.barh([v + h / 2 for v in y], med, height=h, color=OURS, zorder=2, label="median")
        ax.barh([v - h / 2 for v in y], p99, height=h, color="#9ec5f0", zorder=2,
                label="99th percentile")
        for yi, a, b in zip(y, med, p99):
            ax.text(a + 0.08, yi + h / 2, f"{a:.1f}×", va="center", fontsize=8.5, color=INK)
            ax.text(b + 0.08, yi - h / 2, f"{b:.1f}×", va="center", fontsize=8.5, color=INK)
        ax.axvline(1, color=INK, linewidth=1.1, zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels([x["config"] for x in rows], fontsize=9)
        ax.set_xlim(0, max(med + p99) * 1.22)
        ax.grid(axis="y", visible=False)
        ax.tick_params(length=0)
        ax.set_title(f"{rounds} rounds ({rows[0]['detectors']} detectors)", fontsize=10,
                     color=INK_SECONDARY, loc="left")
        ax.set_xlabel("times faster than NVIDIA")
    fig.legend(handles=[Patch(color=OURS, label="median latency"),
                        Patch(color="#9ec5f0", label="99th-percentile latency")],
               loc="lower center", ncol=2, fontsize=9.5, bbox_to_anchor=(0.58, 0.0))
    titled(fig, "Real-time decoding on Bring's code: times faster than NVIDIA's stack",
           f"Last measurement to correction, p = {p}, {rows[0]['shots']:,} shots per setting. "
           "Rows are the BP+OSD settings Quantinuum used on Helios.")
    save(fig, "realtime_latency.png")


def relay_speedup():
    """Relay-BP speed as times faster than the reference, single and batched."""
    rl = _load("relay")
    if not rl:
        return
    rows = rl["rows"]
    labels = [f"{r['code'].split(']]')[0]}]], {r['setting']}" for r in rows]
    single = [r["ref_single_us"][0] / r["ours_single_us"][0] for r in rows]
    batch = [r["ref_batch_ms_per_shot"] / r["ours_batch_ms_per_shot"] for r in rows]
    y = list(range(len(rows)))[::-1]
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    fig.subplots_adjust(left=0.36, right=0.95, top=0.76, bottom=0.2)
    h = 0.36
    ax.barh([v + h / 2 for v in y], batch, height=h, color=OURS, zorder=2)
    ax.barh([v - h / 2 for v in y], single, height=h, color="#9ec5f0", zorder=2)
    for yi, a, b in zip(y, batch, single):
        box = dict(facecolor=SURFACE, edgecolor="none", pad=1.0)
        ax.text(a + 0.04, yi + h / 2, f"{a:.2f}×", va="center", fontsize=8.5, color=INK, bbox=box,
                zorder=5)
        ax.text(b + 0.04, yi - h / 2, f"{b:.2f}×", va="center", fontsize=8.5, color=INK, bbox=box,
                zorder=5)
    ax.axvline(1, color=INK, linewidth=1.1, zorder=3)
    ax.text(1.02, len(rows) - 0.45, "same speed", fontsize=8.5, color=INK_SECONDARY)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0, max(batch + single) * 1.2)
    ax.grid(axis="y", visible=False)
    ax.tick_params(length=0)
    ax.set_xlabel("times faster than NVIDIA's Relay-BP (below 1 = slower)")
    fig.legend(handles=[Patch(color=OURS, label="batch of 1,000"),
                        Patch(color="#9ec5f0", label="one syndrome (median)")],
               loc="lower center", ncol=2, fontsize=9.5, bbox_to_anchor=(0.62, 0.0))
    titled(fig, "Relay-BP speed against NVIDIA's",
           f"Circuit-level noise, p = {rl['p']}. Accuracy is the same: see the table in "
           "docs/relay-bp.md.")
    save(fig, "relay.png")


def main():
    headline_speed()
    headline_accuracy()
    relay_speedup()
    realtime_speedup()
    logical_error_rate()
    circuit_level()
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
