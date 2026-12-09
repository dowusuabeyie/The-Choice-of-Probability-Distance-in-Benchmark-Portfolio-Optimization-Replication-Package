"""Fig 3 OptimalTerminalWealthQuantiles."""
from __future__ import annotations

from pathlib import Path
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter
import numpy as np
import pandas as pd


ROOT_DIR = Path(os.environ.get('REPLICATION_FIGURE_DIR', Path(__file__).resolve().parent))
DATA_DIR = ROOT_DIR / "data"
PLOTS_DIR = ROOT_DIR / "plots"
SCRIPT_NAME = Path(__file__).stem
SOURCE_CSV = DATA_DIR / "Fig_3_OptimalTerminalWealthQuantiles_source.csv"


def panel_filename(panel: str) -> str:
    return f"Fig_3{panel[-1]}_OptimalTerminalWealthQuantiles"


COLORS = {
    "benchmark": "#8A969E",
    "W2": "#000000",
    "W3": "#FF00FF",
    "weighted_W2": "#FFA500",
    "adaptive": "#FF0000",
    "cyan": "#00FFFF",
}
LINE_STYLES = {
    "benchmark": "--",
    "W2": "-",
    "W3": "--",
    "weighted_W2": "-.",
    "adaptive": ":",
}
LINE_WIDTHS = {
    "benchmark": 1.0,
    "W2": 1.0,
    "W3": 1.0,
    "weighted_W2": 1.0,
    "adaptive": 1.0,
}
LEGEND_TEXT = {
    "benchmark": "Benchmark",
    "W2": r"$W_2$",
    "W3": r"$W_3$",
    "weighted_W2": r"Weighted $W_2$",
    "adaptive": r"Adaptive $D_{\mathcal{W}}$",
}
PLOT_ORDER = ("benchmark", "W2", "W3", "weighted_W2", "adaptive")


SETTINGS_3A = {
    "title": "Complete distribution",
    "figsize": (3.5, 2.5),
    "xlim": (0.0, 1.0),
    "x_major_step": 0.2,
    "x_tick_format": "%.1f",
    "ylim": (0.0, 3.0),
    "y_major_step": 0.5,
    "y_tick_format": "%.1f",
    "xlabel": r"Quantile rank $u$",
    "ylabel": "Terminal wealth quantile",
    "legend": True,
    "legend_loc": "upper left",
    "legend_fontsize": 8,
    "show_thresholds": False,
}


SETTINGS_3B = {
    "title": "Lower tail and CoIn transition",
    "figsize": (3.5, 2.5),
    "xlim": (0.0, 0.35),
    "x_major_step": 0.05,
    "x_tick_format": "%.2f",
    "ylim": (0.4, 1.2),
    "y_major_step": 0.1,
    "y_tick_format": "%.1f",
    "xlabel": r"Quantile rank $u$",
    "ylabel": "Terminal wealth quantile",
    "legend": True,
    "legend_loc": "lower right",
    "legend_fontsize": 8,
    "show_thresholds": True,
}


def apply_science_style() -> None:
    try:
        import scienceplots
        plt.style.use(["science", "no-latex"])
    except ImportError:
        plt.style.use("default")
        print("SciencePlots not found: using matching manual serif settings.")

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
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
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
        "axes.grid": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def endpoint_ticks(limits: tuple[float, float], step: float) -> np.ndarray:
    """Set major ticks precisely at both axis endpoints."""
    low, high = limits
    n = round((high - low) / step)
    if abs((low + n * step) - high) > 1e-9:
        raise ValueError(f"Use tick step dividing axis range exactly: {limits}, {step}")
    ticks = low + np.arange(n + 1, dtype=float) * step
    ticks[0], ticks[-1] = low, high
    return ticks


def load_quantile_data() -> pd.DataFrame:
    if not SOURCE_CSV.is_file():
        raise FileNotFoundError(
            f"Missing {SOURCE_CSV}. Copy the supplied data folder next to this Python file."
        )
    result = pd.read_csv(SOURCE_CSV)
    expected = {"u", "benchmark", "W2", "W3", "weightedW2", "adaptive"}
    if set(result.columns) != expected:
        raise ValueError(f"Data columns must match {expected}, got {set(result.columns)}")
    if result.isna().any().any() or not result["u"].is_monotonic_increasing:
        raise ValueError("Quantile source data must be sorted and contain no missing values.")
    return result


def make_one_figure(panel: str, settings: dict, df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=settings["figsize"])

    for key in PLOT_ORDER:
        col = "weightedW2" if key == "weighted_W2" else key
        ax.plot(
            df["u"], df[col],
            label=LEGEND_TEXT[key],
            color=COLORS[key],
            ls=LINE_STYLES[key],
            lw=LINE_WIDTHS[key],
            solid_capstyle="round", dash_capstyle="round",
        )

    ax.set_title(settings["title"], loc="left")
    ax.set_xlabel(settings["xlabel"])
    ax.set_ylabel(settings["ylabel"])
    ax.set_xlim(*settings["xlim"])
    ax.set_ylim(*settings["ylim"])

    ax.xaxis.set_major_locator(FixedLocator(endpoint_ticks(settings["xlim"], settings["x_major_step"])))
    ax.yaxis.set_major_locator(FixedLocator(endpoint_ticks(settings["ylim"], settings["y_major_step"])))
    ax.xaxis.set_major_formatter(FormatStrFormatter(settings["x_tick_format"]))
    ax.yaxis.set_major_formatter(FormatStrFormatter(settings["y_tick_format"]))

    ax.minorticks_off()
    ax.tick_params(axis="both", which="major", direction="in", top=True, right=True, labeltop=False, labelright=False)
    ax.grid(False)

    if settings["show_thresholds"]:
        ax.axvline(0.10, ls=":", color="#999999", lw=0.8, zorder=0)
        ax.axvline(0.25, ls=":", color="#999999", lw=0.8, zorder=0)
        ax.text(0.105, 1.07, r"$\alpha=0.10$", fontsize=7.6, color="#555555")
        ax.text(0.255, 1.07, r"$u^*=0.25$", fontsize=7.6, color="#555555")

    if settings["legend"]:
        legend = ax.legend(
            loc=settings["legend_loc"],
            ncol=2,
            fontsize=settings["legend_fontsize"],
            frameon=True,
            fancybox=False,
            facecolor="white",
            edgecolor="none",
            framealpha=1.0,
            handlelength=2.1,
            borderaxespad=0.25,
            labelspacing=0.25,
        )
        legend.set_zorder(10)

    fig.subplots_adjust(left=0.205, right=0.975, bottom=0.22, top=0.89)

    filename = panel_filename(panel)
    for ext in ('pdf',):
        target = PLOTS_DIR / f"{filename}.{ext}"
        if ext == "jpg":
            fig.savefig(target, dpi=450, format="jpg",
                        pil_kwargs={"quality": 95, "subsampling": 0})
        else:
            fig.savefig(target, format=ext)
    plt.close(fig)

    region = df.loc[(df["u"] >= settings["xlim"][0]) & (df["u"] <= settings["xlim"][1])]
    region.to_csv(DATA_DIR / f"{filename}.csv", index=False, float_format="%.17g")
    print(f"Saved {filename} as PDF, SVG, JPG, and CSV.")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    apply_science_style()
    df = load_quantile_data()
    make_one_figure("5A", SETTINGS_3A, df)
    make_one_figure("5B", SETTINGS_3B, df)


if __name__ == "__main__":
    main()
