from __future__ import annotations

"""Fig D 8 HistoricalTradeoff."""

from pathlib import Path
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT_DIR = Path(os.environ.get('REPLICATION_FIGURE_DIR', Path(__file__).resolve().parent))
DATA_DIR = ROOT_DIR / "data"
PLOTS_DIR = ROOT_DIR / "plots"
SCRIPT_NAME = Path(__file__).stem
SOURCE_CSV = DATA_DIR / "Distance_Geometry_Historical_Summary.csv"

DISTANCE_ORDER = ["W2", "W3", "Weighted W2", "Adaptive"]
DISPLAY_NAMES = {
    "W2": r"$W_2$",
    "W3": r"$W_3$",
    "Weighted W2": r"Weighted $W_2$",
    "Adaptive": r"Adaptive $D_{\mathcal{W}}$",
}
UNIVERSE_ORDER = ["Ten industries", "Six size/value"]
UNIVERSE_LABELS = {
    "Ten industries": "US 10 industry portfolio",
    "Six size/value": "US 6 size and book-to-market portfolio",
}
UNIVERSE_MARKERS = {
    "Ten industries": "o",
    "Six size/value": "^",
}
UNIVERSE_COLORS = {
    "Ten industries": "#000000",
    "Six size/value": "#FFA500",
}

FIGSIZE = (3.5, 2.5)
MARKERSIZE = 38
EDGEWIDTH = 0.5
GRID_COLOR = "#B7B7B7"
GRID_ALPHA = 0.55
GRID_WIDTH = 0.7
GRID_STYLE = (0, (10, 5))
VERTICAL_GRID_OFFSET = 0.20

FIG5A_TITLE = "Downside wealth performance"
FIG5A_YLABEL = "Worst decile improvement (pp)"
FIG5A_YLIM = (3.0, 4.2)
FIG5A_YSTEP = 0.2

FIG5B_TITLE = "Benchmark tracking"
FIG5B_YLABEL = "Tracking RMSE (pp)"
FIG5B_YLIM = (1.6, 2.4)
FIG5B_YSTEP = 0.1


def apply_science_style() -> None:
    try:
        import scienceplots
        plt.style.use(["science", "no-latex"])
    except ImportError:
        plt.style.use("default")

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.8,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "black",
        "axes.labelcolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.grid": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def make_ticks(bounds: tuple[float, float], step: float) -> np.ndarray:
    lo, hi = bounds
    n = int(round((hi - lo) / step))
    if n < 1 or not np.isclose(lo + n * step, hi, atol=1e-10):
        raise ValueError(f"Axis endpoints {bounds} must be multiples of step {step}.")
    return np.linspace(lo, hi, n + 1)


def figure_stem(panel: str) -> str:
    if panel == "5A":
        return "Fig_D_8A_DownsideWealthPerformance"
    if panel == "5B":
        return "Fig_D_8B_BenchmarkTracking"
    return f"Fig_{panel}_{SCRIPT_NAME}"


def load_broad_summary() -> pd.DataFrame:
    df = pd.read_csv(SOURCE_CSV)
    df = df[df["calibration"] == "broad"].copy()
    df["distance"] = pd.Categorical(df["distance"], DISTANCE_ORDER, ordered=True)
    df["universe"] = pd.Categorical(df["universe"], UNIVERSE_ORDER, ordered=True)
    df = df.sort_values(["distance", "universe"])
    return df


def add_horizontal_reference_lines(ax: plt.Axes, ylim: tuple[float, float], ystep: float) -> None:
    for y in make_ticks(ylim, ystep)[1:-1]:
        ax.axhline(
            y, color=GRID_COLOR, lw=GRID_WIDTH, ls=GRID_STYLE,
            alpha=GRID_ALPHA, zorder=0,
        )


def add_vertical_reference_lines(ax: plt.Axes, x: np.ndarray) -> None:
    for center in x:
        for guide_x in (center - VERTICAL_GRID_OFFSET, center + VERTICAL_GRID_OFFSET):
            ax.axvline(
                guide_x, color=GRID_COLOR, lw=GRID_WIDTH, ls=GRID_STYLE,
                alpha=GRID_ALPHA, zorder=0,
            )


def make_plot(panel_tag: str, df: pd.DataFrame, value_col: str, title: str,
              ylabel: str, ylim: tuple[float, float], ystep: float) -> None:
    fig, ax = plt.subplots(figsize=FIGSIZE)

    x = np.arange(len(DISTANCE_ORDER), dtype=float)
    add_horizontal_reference_lines(ax, ylim, ystep)
    add_vertical_reference_lines(ax, x)

    offsets = {"Ten industries": -0.035, "Six size/value": 0.035}
    for universe in UNIVERSE_ORDER:
        sub = df[df["universe"] == universe].set_index("distance").loc[DISTANCE_ORDER].reset_index()
        y = sub[value_col].to_numpy(dtype=float)
        xx = x + offsets[universe]
        color = UNIVERSE_COLORS[universe]
        ax.scatter(
            xx, y, s=MARKERSIZE, marker=UNIVERSE_MARKERS[universe],
            facecolors=color, edgecolors=color, linewidths=EDGEWIDTH, zorder=3,
        )

    ax.set_title(title, loc="left")
    ax.set_ylabel(ylabel)
    ax.set_xlim(-0.55, len(DISTANCE_ORDER) - 0.45)
    ax.set_ylim(*ylim)
    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY_NAMES[d] for d in DISTANCE_ORDER])
    ax.yaxis.set_major_locator(FixedLocator(make_ticks(ylim, ystep)))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.minorticks_off()
    ax.tick_params(axis="both", which="major", top=True, right=True, direction="in")
    ax.grid(False)

    handles = [
        Line2D([], [], color=UNIVERSE_COLORS[uni], marker=UNIVERSE_MARKERS[uni],
               linestyle="None", markersize=5, markerfacecolor=UNIVERSE_COLORS[uni],
               markeredgecolor=UNIVERSE_COLORS[uni], label=UNIVERSE_LABELS[uni])
        for uni in UNIVERSE_ORDER
    ]
    ax.legend(handles=handles, loc="upper left", ncol=1, frameon=True,
              handlelength=1.0, borderaxespad=0.3, labelspacing=0.3)

    fig.tight_layout(pad=0.8)
    stem = figure_stem(panel_tag)
    for ext in ('pdf',):
        out = PLOTS_DIR / f"{stem}.{ext}"
        if ext == "jpg":
            fig.savefig(out, format="jpg", dpi=450, bbox_inches="tight", pad_inches=0.08,
                        pil_kwargs={"quality": 95, "subsampling": 0})
        else:
            fig.savefig(out, format=ext, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def main() -> None:
    if not SOURCE_CSV.exists():
        raise FileNotFoundError(f"Missing historical summary file: {SOURCE_CSV}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    apply_science_style()

    df = load_broad_summary()
    plot_df = df[["universe", "distance", "lower_tail_gain", "tracking_RMSE_month"]].copy()
    plot_df["downside_pp"] = 100.0 * plot_df["lower_tail_gain"]
    plot_df["tracking_pp"] = 100.0 * plot_df["tracking_RMSE_month"]
    plot_df.to_csv(DATA_DIR / f"{SCRIPT_NAME}_plotted_values.csv", index=False, float_format="%.12g")

    make_plot("5A", plot_df, "downside_pp", FIG5A_TITLE, FIG5A_YLABEL, FIG5A_YLIM, FIG5A_YSTEP)
    make_plot("5B", plot_df, "tracking_pp", FIG5B_TITLE, FIG5B_YLABEL, FIG5B_YLIM, FIG5B_YSTEP)
    print("Saved Figure D.8A and Figure D.8B.")


if __name__ == "__main__":
    main()
