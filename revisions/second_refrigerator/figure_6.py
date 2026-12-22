"""Figure 6. Frozen-model transfer to the second refrigerator."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np


def draw(data, output):
    specs = [
        (
            "fridge_current_C",
            "DDL_P2_C",
            "BLE_processed_C",
            "#0072B2",
            r"(a)  Refrigerator-reported pathway ($T_{\mathrm{BLE}}$) to $T_{\mathrm{P2}}$",
        ),
        (
            "CEN_C",
            "DDL_P2_C",
            "CEN_LSTM_C",
            "#009E73",
            r"(b)  Central BME280 air-temperature pathway ($T_{280}$) to $T_{\mathrm{P2}}$",
        ),
        (
            "RFL_C",
            "DDL_P1_C",
            "RFL_LSTM_C",
            "#009E73",
            r"(c)  Lower front-right BME280 air-temperature pathway ($T_{280}$) to $T_{\mathrm{P1}}$",
        ),
    ]
    events = data.dropna(subset=["event_label"]).drop_duplicates("event_label")
    positions = [
        (0.065, 0.88),
        (0.17, 0.13),
        (0.192, 0.88),
        (0.36, 0.88),
        (0.317, 0.15),
        (0.46, 0.88),
        (0.475, 0.15),
        (0.597, 0.88),
        (0.744, 0.88),
        (0.68, 0.15),
    ]
    colors = {
        "predictor": "#9A9A9A",
        "true": "#111111",
        "ble": "#0072B2",
        "bme": "#009E73",
    }
    TRACE_LW, INPUT_LW = 0.85, 0.65
    ymin, ymax = -8, 16
    style = {
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Arial",
            "Helvetica",
            "DejaVu Sans",
        ],
        "font.size": 9,
        "font.weight": "normal",
        "axes.titleweight": "normal",
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.7,
        "text.color": "#000000",
        "axes.labelcolor": "#000000",
        "axes.edgecolor": "#000000",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
    with plt.rc_context(style):
        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(6.77, 5.48), dpi=180)
        fig.subplots_adjust(
            left=0.115, right=0.985, top=0.945, bottom=0.186, hspace=0.32
        )
        start, end = data.index[59], data.index[-1]
        for i, (sensor, target, pred, color, title) in enumerate(specs):
            ax = axes[i]
            frame = data.dropna(subset=[pred])
            t = frame.index
            measured = frame[target]
            ax.set_ylim(ymin, ymax)

            for lo, hi, fill in [
                (ymin, 2, "#DCE8F4"),
                (2, 8, "#E7F1E0"),
                (8, ymax, "#FAE2DE"),
            ]:
                ax.axhspan(
                    lo,
                    hi,
                    color=fill,
                    lw=0,
                    zorder=0,
                )

            for limit, shade in [
                (2, "#1F5C99"),
                (8, "#B3271E"),
            ]:
                ax.axhline(
                    limit,
                    color=shade,
                    lw=0.9,
                    ls=(0, (5, 2.5)),
                    zorder=1,
                )

                ax.annotate(
                    f"{limit} °C",
                    xy=(0.992, limit),
                    xycoords=(
                        "axes fraction",
                        "data",
                    ),
                    xytext=(
                        0,
                        -2.5 if limit == 2 else 2.5,
                    ),
                    textcoords="offset points",
                    ha="right",
                    va=("top" if limit == 2 else "bottom"),
                    fontsize=7,
                    color=shade,
                    zorder=6,
                )

            ax.plot(
                t,
                frame[sensor],
                color=colors["predictor"],
                lw=INPUT_LW,
                alpha=0.68,
                zorder=2,
            )
            ax.plot(t, frame[pred], color=color, lw=TRACE_LW, zorder=3)
            ax.plot(t, measured, color=colors["true"], lw=TRACE_LW, zorder=4)
            ax.set_yticks([-5, 0, 5, 10, 15])
            ax.set_ylabel("Temperature\n(°C)", linespacing=1.18)
            ax.yaxis.set_label_coords(-0.071, 0.5)
            ax.grid(axis="y", color="white", lw=0.4, alpha=0.85)
            ax.set_xlim(start, end)
            ax.tick_params(top=False, right=False, direction="out")
            ax.set_title(title, loc="left", fontweight="bold", pad=5, color="#222222")
            if i == 0:
                for e, position in zip(events.itertuples(), positions, strict=True):
                    event_x = mdates.date2num(pd.Timestamp(e.event_start))
                    event_y = np.interp(event_x, mdates.date2num(t), frame[target])
                    upper = position[1] > 0.5
                    label = e.event_label.replace("Setpoint ", "Setpoint\n").replace(
                        "-", "−"
                    )
                    ax.annotate(
                        label,
                        xy=(event_x, event_y),
                        xycoords="data",
                        xytext=position,
                        textcoords="axes fraction",
                        ha="center",
                        va="center",
                        fontsize=7.5,
                        color="#222222",
                        linespacing=1.15,
                        zorder=8,
                        bbox=dict(
                            boxstyle="round,pad=0.13",
                            fc=("#F6E7E3" if upper else "#E0E9F0"),
                            ec="none",
                            alpha=0.90,
                        ),
                        arrowprops=dict(
                            arrowstyle="-|>",
                            color="#8064A2",
                            lw=0.70,
                            mutation_scale=7,
                            shrinkA=2,
                            shrinkB=0,
                            connectionstyle=("arc3,rad=0"),
                        ),
                    )
        ticks = pd.date_range(start.ceil("12h"), end.floor("12h"), freq="12h")
        ax.set_xticks(ticks, [v.strftime("%d %b") for v in ticks], fontsize=8)
        ax.tick_params(axis="x", pad=3)
        for v in ticks:
            ax.annotate(
                v.strftime("%H:%M"),
                xy=(mdates.date2num(v), 0),
                xycoords=ax.get_xaxis_transform(),
                xytext=(0, -18),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=6.5,
                annotation_clip=False,
            )
        handles = [
            Line2D(
                [],
                [],
                color=colors["predictor"],
                lw=INPUT_LW,
                alpha=0.68,
                label="Input temperature",
            ),
            Line2D(
                [],
                [],
                color=colors["true"],
                lw=TRACE_LW,
                label="Measured probe temperature",
            ),
            Line2D(
                [],
                [],
                color=colors["ble"],
                lw=TRACE_LW,
                label="BLE estimate with guardrails",
            ),
            Line2D([], [], color=colors["bme"], lw=TRACE_LW, label="BME280 estimate"),
        ]
        for items, y in [
            (handles, 0.075),
            ([Patch(fc="#E7F1E0", label="2–8 °C storage window")], 0.043),
        ]:
            fig.legend(
                handles=items,
                loc="lower center",
                bbox_to_anchor=(0.5, y),
                ncol=len(items),
                frameon=False,
                fontsize=8,
                columnspacing=0.96,
                handlelength=1.5,
                handletextpad=0.55,
                handleheight=1.25,
                borderaxespad=0,
            )
        fig.savefig(
            output,
            bbox_inches="tight",
            pad_inches=0.04,
            facecolor="white",
            transparent=False,
            dpi=600,
        )
        plt.close(fig)
