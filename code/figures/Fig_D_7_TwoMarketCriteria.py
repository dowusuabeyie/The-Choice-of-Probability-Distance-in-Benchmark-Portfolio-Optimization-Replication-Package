from __future__ import annotations

"""Fig D 7 TwoMarketCriteria."""

from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter

ROOT_DIR = Path(os.environ.get('REPLICATION_FIGURE_DIR', Path(__file__).resolve().parent))
DATA_DIR = ROOT_DIR / "data"
PLOTS_DIR = ROOT_DIR / "plots"
SOURCE_CSV = DATA_DIR / "Fig_D_7_TwoMarketCriteria_source.csv"

DISTANCE_ORDER = ["W2", "W3", "Weighted W2", "Adaptive"]
DISPLAY_NAMES = {
    "W2": r"$W_2$",
    "W3": r"$W_3$",
    "Weighted W2": r"Weighted $W_2$",
    "Adaptive": r"Adaptive $D_{\mathcal{W}}$",
}
MARKET_ORDER = ["One-factor market", "Five-year SIR-CEV"]
MARKET_TITLES = {
    "One-factor market": "One-factor market",
    "Five-year SIR-CEV": "Five-year SIR–CEV market",
}

DISTANCE_COLORS = {
    "W2": "#000000",
    "W3": "#FFA500",
    "Weighted W2": "#FF00FF",
    "Adaptive": "#00FFFF",
}

FIGSIZE = (3.3, 4.3)
MARKERSIZE = 38
EDGEWIDTH = 0.5
GRID_COLOR = "#B7B7B7"
GRID_ALPHA = 0.55
GRID_WIDTH = 0.7
GRID_STYLE = (0, (10, 5))
VERTICAL_GRID_OFFSET = 0.20

FIGURE_SPECS = (
    ("4A", "Lower-tail wealth gain", "lower_tail_gain", "Fig_D_7A_LowerTailWealthGain",
      ((0.055, 0.075, 0.005), (0.20, 0.28, 0.02))),
    ("4B", "Benchmark-tracking RMSE", "tracking_rmse", "Fig_D_7B_BenchmarkTracking",
      ((0.022, 0.030, 0.002), (0.105, 0.130, 0.005))),
    ("4C", r"Calibration response ($L^2$)", "calibration_response_l2", "Fig_D_7C_CalibrationResponse",
      ((0.000, 0.010, 0.002), (0.008, 0.028, 0.004))),
)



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


def make_ticks(lo: float, hi: float, step: float) -> np.ndarray:
    n = int(round((hi - lo) / step))
    if n < 1 or not np.isclose(lo + step * n, hi, atol=1e-10):
        raise ValueError(f"Invalid grid: {(lo, hi, step)}")
    return np.linspace(lo, hi, n + 1)


def load_plotted_values() -> pd.DataFrame:
    columns = ["market", "distance", "lower_tail_gain", "tracking_rmse", "calibration_response_l2"]
    values = pd.read_csv(SOURCE_CSV)

    if any(c not in values.columns for c in columns):
        raise ValueError("Figure D.7 source CSV has missing columns.")
    if len(values) != 8 or values.duplicated(["market", "distance"]).any():
        raise ValueError("Expected exactly one row per market x distance (8 rows).")
    for market in MARKET_ORDER:
        found = set(values.loc[values.market == market, "distance"])
        if found != set(DISTANCE_ORDER):
            raise ValueError(f"Missing distance results for {market}: {found}")
    for col in columns[2:]:
        if not np.isfinite(values[col].to_numpy(dtype=float)).all():
            raise ValueError(f"Non-finite values found in {col}")
    return values


def add_reference_lines(ax: plt.Axes, ticks: np.ndarray) -> None:
    for y in ticks[1:-1]:
        ax.axhline(y, color=GRID_COLOR, lw=GRID_WIDTH,
                   ls=GRID_STYLE, alpha=GRID_ALPHA, zorder=0)

    for center in np.arange(len(DISTANCE_ORDER), dtype=float):
        for x in (center - VERTICAL_GRID_OFFSET, center + VERTICAL_GRID_OFFSET):
            ax.axvline(x, color=GRID_COLOR, lw=GRID_WIDTH,
                       ls=GRID_STYLE, alpha=GRID_ALPHA, zorder=0)


def make_figure(values: pd.DataFrame, title: str, value_col: str,
                stem: str, scales: tuple[tuple[float, float, float], ...]) -> None:
    fig, axes = plt.subplots(2, 1, figsize=FIGSIZE, sharex=True)
    x = np.arange(len(DISTANCE_ORDER), dtype=float)
    for ax, market, (lo, hi, step) in zip(axes, MARKET_ORDER, scales):
        sub = values.loc[values.market == market].set_index("distance").loc[DISTANCE_ORDER]
        y = sub[value_col].to_numpy(dtype=float)
        if y.min() < lo or y.max() > hi:
            raise ValueError(f"{title}: values outside selected axis range for {market}")

        ticks = make_ticks(lo, hi, step)
        add_reference_lines(ax, ticks)
        for center, distance, val in zip(x, DISTANCE_ORDER, y):
            clr = DISTANCE_COLORS[distance]
            ax.scatter(center, val, s=MARKERSIZE, marker="o",
                       facecolors=clr, edgecolors=clr,
                       linewidths=EDGEWIDTH, zorder=3)

        ax.set_title(MARKET_TITLES[market], loc="left", pad=5, fontsize=8.9)
        ax.set_ylabel("Wealth units")
        ax.set_xlim(-0.55, len(DISTANCE_ORDER) - 0.45)
        ax.set_ylim(lo, hi)
        ax.set_xticks(x)
        ax.set_xticklabels([DISPLAY_NAMES[d] for d in DISTANCE_ORDER])
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        ax.minorticks_off()
        ax.tick_params(axis="both", which="major", top=True, right=True, direction="in")
        ax.grid(False)

    axes[0].tick_params(axis="x", labelbottom=True)
    axes[1].tick_params(axis="x", labelbottom=True)
    fig.suptitle(title, x=0.18, y=0.99, ha="left", fontsize=10)
    fig.subplots_adjust(left=0.18, right=0.985, top=0.91, bottom=0.115, hspace=0.3)
    for ext in ('pdf',):
        destination = PLOTS_DIR / f"{stem}.{ext}"
        if ext == "jpg":
            fig.savefig(destination, format=ext, dpi=450,
                        bbox_inches="tight", pad_inches=0.08,
                        pil_kwargs={"quality": 95, "subsampling": 0})
        else:
            fig.savefig(destination, format=ext,
                        bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    apply_science_style()
    values = load_plotted_values()
    for panel, title, value_col, stem, scales in FIGURE_SPECS:
        make_figure(values, title, value_col, stem, scales)
        print(f"Saved Figure D.7{panel}: {stem} (PDF/SVG/JPG)")
    print(f"Auditable plotted values: {SOURCE_CSV}")


if __name__ == "__main__":
    main()
