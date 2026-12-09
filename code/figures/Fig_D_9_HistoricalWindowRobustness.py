from __future__ import annotations

"""Fig D 9 HistoricalWindowRobustness."""

from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerBase

ROOT_DIR = Path(os.environ.get('REPLICATION_FIGURE_DIR', Path(__file__).resolve().parent))
DATA_DIR = ROOT_DIR / "data"
PLOTS_DIR = ROOT_DIR / "plots"
SOURCE_CSV = DATA_DIR / "Fig_D_9_HistoricalWindowRobustness_source.csv"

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
UNIVERSE_COLORS = {
    "Ten industries": "#000000",
    "Six size/value": "#FFA500",
}

FIGSIZE = (3.5, 2.5)
GRID_COLOR = "#B7B7B7"
GRID_ALPHA = 0.55
GRID_WIDTH = 0.7
GRID_STYLE = (0, (10, 5))
VERTICAL_GRID_OFFSET = 0.2
TITLE = "Benchmark tracking"
YLABEL = "RMSE (pp)"
YLIM = (1.6, 2.5)
YSTEP = 0.1
UNIVERSE_OFFSETS = {"Ten industries": -0.09, "Six size/value": 0.09}
CONNECTOR_LINEWIDTH = 0.8
SQUARE_SIZE = 25
CIRCLE_SIZE = 25
EDGEWIDTH = 0.6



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


def load_values() -> pd.DataFrame:
    cols = ["universe", "distance", "tracking_60_pp", "tracking_120_pp", "improvement_pp"]
    df = pd.read_csv(SOURCE_CSV)
    if any(c not in df.columns for c in cols):
        raise ValueError("Source CSV is missing required columns.")
    if len(df) != 8 or df.duplicated(["universe", "distance"]).any():
        raise ValueError("Expected exactly one row per universe x distance combination.")
    return df


def add_reference_lines(ax: plt.Axes) -> None:
    for y in make_ticks(YLIM, YSTEP)[1:-1]:
        ax.axhline(y, color=GRID_COLOR, lw=GRID_WIDTH, ls=GRID_STYLE,
                   alpha=GRID_ALPHA, zorder=0)
    for center in np.arange(len(DISTANCE_ORDER), dtype=float):
        for x in (center - VERTICAL_GRID_OFFSET, center + VERTICAL_GRID_OFFSET):
            ax.axvline(x, color=GRID_COLOR, lw=GRID_WIDTH, ls=GRID_STYLE,
                       alpha=GRID_ALPHA, zorder=0)


class ConnectedWindowLegendHandler(HandlerBase):
    """Legend key: open 60-month square -- line -- filled 120-month circle."""

    def create_artists(self, legend, orig_handle, xdescent, ydescent,
                       width, height, fontsize, trans):
        color = orig_handle.get_color()
        left = xdescent + 0.16 * width
        right = xdescent + 0.84 * width
        mid_y = ydescent + 0.5 * height
        connector = Line2D([left, right], [mid_y, mid_y],
                           color=color, linewidth=CONNECTOR_LINEWIDTH,
                           transform=trans)
        open_square = Line2D([left], [mid_y], linestyle="None", marker="s",
                             markersize=4.6, markerfacecolor="none",
                             markeredgecolor=color, markeredgewidth=EDGEWIDTH,
                             transform=trans)
        filled_circle = Line2D([right], [mid_y], linestyle="None", marker="o",
                               markersize=4.6, markerfacecolor=color,
                               markeredgecolor=color, markeredgewidth=EDGEWIDTH,
                               transform=trans)
        return [connector, open_square, filled_circle]


def make_plot(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    x = np.arange(len(DISTANCE_ORDER), dtype=float)
    add_reference_lines(ax)

    for universe in UNIVERSE_ORDER:
        sub = df[df["universe"] == universe].set_index("distance").loc[DISTANCE_ORDER].reset_index()
        color = UNIVERSE_COLORS[universe]
        xx = x + UNIVERSE_OFFSETS[universe]
        y60 = sub["tracking_60_pp"].to_numpy(dtype=float)
        y120 = sub["tracking_120_pp"].to_numpy(dtype=float)

        for xi, ys, yc in zip(xx, y60, y120):
            ax.plot([xi, xi], [ys, yc], color=color,
                    lw=CONNECTOR_LINEWIDTH, zorder=2)

        ax.scatter(xx, y60, s=SQUARE_SIZE, marker="s",
                   facecolors="none", edgecolors=color,
                   linewidths=EDGEWIDTH, zorder=3)
        ax.scatter(xx, y120, s=CIRCLE_SIZE, marker="o",
                   facecolors=color, edgecolors=color,
                   linewidths=EDGEWIDTH, zorder=4)

    ax.set_title(TITLE, loc="left")
    ax.set_ylabel(YLABEL)
    ax.set_xlim(-0.55, len(DISTANCE_ORDER) - 0.45)
    ax.set_ylim(*YLIM)
    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY_NAMES[d] for d in DISTANCE_ORDER])
    ax.yaxis.set_major_locator(FixedLocator(make_ticks(YLIM, YSTEP)))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.minorticks_off()
    ax.tick_params(axis="both", which="major", top=True, right=True, direction="in")
    ax.grid(False)

    handles = [
        Line2D([], [], color=UNIVERSE_COLORS[uni],
               label=UNIVERSE_LABELS[uni])
        for uni in UNIVERSE_ORDER
    ]
    ax.legend(handles=handles,
              handler_map={Line2D: ConnectedWindowLegendHandler()},
              loc="upper left", ncol=1, frameon=True,
              handlelength=2.3, borderaxespad=0.3, labelspacing=0.3)

    fig.tight_layout(pad=0.8)
    stem = "Fig_D_9_HistoricalWindowRobustness"
    for ext in ('pdf',):
        out = PLOTS_DIR / f"{stem}.{ext}"
        if ext == "jpg":
            fig.savefig(out, format="jpg", dpi=450, bbox_inches="tight", pad_inches=0.08,
                        pil_kwargs={"quality": 95, "subsampling": 0})
        else:
            fig.savefig(out, format=ext, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    apply_science_style()
    df = load_values()
    df.to_csv(DATA_DIR / "Fig_D_9_HistoricalWindowRobustness_plotted_values.csv",
              index=False, float_format="%.12g")
    make_plot(df)
    print("Saved Figure D.9.")


if __name__ == "__main__":
    main()
