import csv
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter

matplotlib.use("Agg")
base = Path(__file__).resolve().parent
data = base / "results/bootstrap_intervals.csv"
rows = list(csv.DictReader(data.open()))

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#1A1A1A",
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
    }
)
fig, axs = plt.subplots(2, 2, figsize=(6.75, 4.65), layout="constrained")
scales = {
    "holdout": ((-0.02, 0.08), [-0.02, 0, 0.02, 0.04, 0.06, 0.08]),
    "prospective": ((-0.05, 0.30), [-0.05, 0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]),
}
for i, (ax, (split, metric)) in enumerate(
    zip(axs.flat, [(s, m) for s in ("holdout", "prospective") for m in ("rmse", "mae")])
):
    sel = [r for r in rows if r["dataset"] == split and r["metric"] == metric]
    assert [int(r["block_observations"]) for r in sel] == [60, 120, 240, 480]
    ax.axvline(0, color="#1A1A1A", ls="--", lw=0.75)
    ax.grid(axis="y", color="#D9D9D9", lw=0.55)
    for y, r in enumerate(sel):
        primary = r["primary"] == "True"
        color = "#009E73" if primary else "#555555"
        ax.hlines(
            y,
            float(r["lower_95_C"]),
            float(r["upper_95_C"]),
            color=color,
            lw=2 if primary else 1.15,
        )
        ax.plot(
            float(r["observed_difference_C"]),
            y,
            "o",
            mfc=color if primary else "white",
            mec=color,
            ms=4.6,
        )
    ax.set_yticks(range(4), ["60", "120", "240", "480"])
    ax.set_ylim(3.45, -0.45)
    ax.set_title(f"({chr(97 + i)}) {split.capitalize()} {metric.upper()}", loc="left")
    ax.set_xlabel("Ridge minus LSTM (°C)")
    if i % 2 == 0:
        ax.set_ylabel("Block length (observations)")
    limits, ticks = scales[split]
    assert all(
        limits[0] < float(r["lower_95_C"]) < float(r["upper_95_C"]) < limits[1]
        for r in sel
    )
    ax.set_xlim(*limits)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda x, _: f"{x:.2f}".replace("-", "−"))
    )
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
for left, right in axs:
    assert abs(left.get_position().width - right.get_position().width) < 1e-9
    for ax in (left, right):
        b = [t.get_window_extent(renderer) for t in ax.get_xticklabels()]
        assert all(a.x1 < c.x0 for a, c in zip(b, b[1:])), "Tick labels overlap"
for ext in ("png", "pdf"):
    fig.savefig(base / f"Figure_S7.{ext}", dpi=600, facecolor="white")
