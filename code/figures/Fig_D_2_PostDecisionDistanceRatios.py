"""Fig D 2 PostDecisionDistanceRatios."""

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
SOURCE_CSV = DATA_DIR / "Fig_D_2_PostDecisionDistanceRatios_source.csv"


def panel_filename(panel: str) -> str:
    return f"Fig_D_2{panel[-1]}_PostDecisionDistanceRatios"


COLORS = {
    "W2": "#FF00FF",
    "W3": "#FFA500",
    "weightedW2": "#0000FF",
    "adaptive": "#FF0000",
    "reference": "#A9A9A9",
}
DISPLAY_NAMES = {
    "W2": r"$W_2$",
    "W3": r"$W_3$",
    "weightedW2": r"Weighted $W_2$",
    "adaptive": r"Adaptive $D_{\mathcal{W}}$",
}
PLOT_ORDER = ["W2", "W3", "weightedW2", "adaptive"]

LINE_STYLES = {name: "-" for name in PLOT_ORDER}
LINE_WIDTHS = {name: 1.0 for name in PLOT_ORDER}
REFERENCE_LINE_WIDTH = 0.8
REFERENCE_ALPHA = 0.85
REFERENCE_HLINE = 1.0
REFERENCE_VLINE = 0.075

SETTINGS_B2A = {
    "calibration": "down",
    "title": "Lower-tail calibration",
    "figsize": (3.0, 2.2),
    "xlim": (0.02, 0.12),
    "x_major_step": 0.02,
    "x_tick_format": "%.2f",
    "ylim": (0.8, 1.3),
    "y_major_step": 0.1,
    "y_tick_format": "%.1f",
    "xlabel": r"Physical annual drift $\mu'$",
    "ylabel": r"Distance-to-tolerance ratio $D/\varepsilon$",
    "legend": True,
    "legend_loc": "upper right",
    "legend_ncol": 2,
    "legend_fontsize": 8,
    "legend_frameon": False,
}
SETTINGS_B2B = {
    "calibration": "broad",
    "title": "Broad calibration",
    "figsize": (3.0, 2.2),
    "xlim": (0.02, 0.12),
    "x_major_step": 0.02,
    "x_tick_format": "%.2f",
    "ylim": (0.8, 1.3),
    "y_major_step": 0.1,
    "y_tick_format": "%.1f",
    "xlabel": r"Physical annual drift $\mu'$",
    "ylabel": r"Distance-to-tolerance ratio $D/\varepsilon$",
    "legend": True,
    "legend_loc": "upper right",
    "legend_ncol": 2,
    "legend_fontsize": 8,
    "legend_frameon": False,
}
PANEL_SETTINGS = {"A": SETTINGS_B2A, "B": SETTINGS_B2B}


def make_ticks(bounds: tuple[float, float], step: float) -> np.ndarray:
    """Major ticks include both axis endpoints, with no off-axis ticks."""
    lower, upper = bounds
    n = int(round((upper - lower) / step))
    if n < 1 or not np.isclose(lower + n * step, upper, atol=1e-10):
        raise ValueError(f"Axis endpoints {bounds} must be multiples of step {step}.")
    return np.linspace(lower, upper, n + 1)


def apply_science_style() -> None:
    try:
        import scienceplots
        plt.style.use(["science", "no-latex"])
    except ImportError:
        plt.style.use("default")
        print("SciencePlots not found; using matching manual serif settings.")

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
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.top": True,
        "ytick.right": True,
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.grid": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def load_data() -> pd.DataFrame:
    if not SOURCE_CSV.exists():
        raise FileNotFoundError(f"Missing source data: {SOURCE_CSV}")
    df = pd.read_csv(SOURCE_CSV)
    required = {"calibration", "distance", "physical_drift",
                "initial_radius", "shifted_distance", "ratio"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Source data is missing columns: {sorted(missing)}")
    if len(df) != 24:
        raise ValueError(f"Expected 24 rows, found {len(df)}")
    if df.duplicated(["calibration", "distance", "physical_drift"]).any():
        raise ValueError("Duplicate distance/scenario/drift rows in source data")
    if not np.allclose(df["shifted_distance"] / df["initial_radius"], df["ratio"]):
        raise ValueError("Ratio column is inconsistent with the original distances and radii")
    for calibration in ("down", "broad"):
        for metric in PLOT_ORDER:
            sub = df.loc[(df["calibration"] == calibration) & (df["distance"] == metric)]
            if len(sub) != 3:
                raise ValueError(f"Expected 3 drift scenarios for {calibration} / {metric}")
    return df


def save_plot(fig: plt.Figure, stem: str) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    for extension in ('pdf',):
        output = PLOTS_DIR / f"{stem}.{extension}"
        if extension == "jpg":
            fig.savefig(output, format="jpg", dpi=450,
                        bbox_inches="tight", pad_inches=0.08,
                        pil_kwargs={"quality": 95, "subsampling": 0})
        else:
            fig.savefig(output, format=extension,
                        bbox_inches="tight", pad_inches=0.08)
        print(f"Saved {output}")
    plt.close(fig)


def plot_panel(data: pd.DataFrame, panel: str, settings: dict) -> None:
    fig, ax = plt.subplots(figsize=settings["figsize"])
    panel_data = data.loc[data["calibration"] == settings["calibration"]]

    for metric in PLOT_ORDER:
        subset = panel_data.loc[panel_data["distance"] == metric].sort_values("physical_drift")
        ax.plot(subset["physical_drift"], subset["ratio"],
                color=COLORS[metric], lw=LINE_WIDTHS[metric],
                ls=LINE_STYLES[metric],
                label=DISPLAY_NAMES[metric], zorder=3)

    ax.axhline(REFERENCE_HLINE, color=COLORS["reference"],
               lw=REFERENCE_LINE_WIDTH, ls="--", alpha=REFERENCE_ALPHA, zorder=1)
    ax.axvline(REFERENCE_VLINE, color=COLORS["reference"],
               lw=REFERENCE_LINE_WIDTH, ls=":", alpha=REFERENCE_ALPHA, zorder=1)

    ax.set_title(settings["title"], loc="left")
    ax.set_xlabel(settings["xlabel"])
    ax.set_ylabel(settings["ylabel"])
    ax.set_xlim(*settings["xlim"])
    ax.set_ylim(*settings["ylim"])
    ax.xaxis.set_major_locator(FixedLocator(make_ticks(settings["xlim"], settings["x_major_step"])))
    ax.yaxis.set_major_locator(FixedLocator(make_ticks(settings["ylim"], settings["y_major_step"])))
    ax.xaxis.set_major_formatter(FormatStrFormatter(settings["x_tick_format"]))
    ax.yaxis.set_major_formatter(FormatStrFormatter(settings["y_tick_format"]))
    ax.minorticks_off()
    ax.tick_params(axis="both", which="major", direction="in", top=True, right=True)
    ax.grid(False)

    if settings["legend"]:
        ax.legend(loc=settings["legend_loc"], ncol=settings["legend_ncol"],
                  fontsize=settings["legend_fontsize"], frameon=settings["legend_frameon"],
                  handlelength=2.0, borderaxespad=0.35, labelspacing=0.4)

    fig.tight_layout(pad=0.8)
    save_plot(fig, panel_filename(panel))


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    apply_science_style()
    df = load_data()
    for panel, settings in PANEL_SETTINGS.items():
        plot_panel(df, panel, settings)


if __name__ == "__main__":
    main()
