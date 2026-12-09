from __future__ import annotations

"""Fig D 4 Combined StatewiseBenchmarkTracking."""

import json
from pathlib import Path
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FormatStrFormatter
import numpy as np
import pandas as pd

ROOT_DIR = Path(os.environ.get('REPLICATION_FIGURE_DIR', Path(__file__).resolve().parent))
DATA_DIR = ROOT_DIR / "data"
PLOTS_DIR = ROOT_DIR / "plots"
SCRIPT_NAME = Path(__file__).stem
SOURCE_NPZ = DATA_DIR / "Fig_D_4_StatewiseBenchmarkTracking_source.npz"

FIG_SIZE = (3.6, 2.6)
X_LIMITS = (0.0, 4.0)
Y_LIMITS = (0.0, 4.0)
X_MAJOR_STEP = 0.5
Y_MAJOR_STEP = 0.5
X_LABEL = r"Benchmark terminal wealth $X_T^B$"
Y_LABEL = r"Optimal terminal wealth $X_T^*$"
TITLE = ""
LEGEND_LOC = "upper left"
LEGEND_TITLE = "RMSE"
SCATTER_ALPHA = 0.24
MARKER_SIZE = 1.6
LINE_WIDTH = 1.25
SAMPLE_SIZE = 7200
SAMPLE_SEED = 1337

COLORS = {
    "equal": "#000000",
    "W2":  "#FF00FF",
    "W3":  "#FFA500",
    "weighted_W2": "#0000FF",
    "adaptive": "#FF0000",
}

DISPLAY_NAMES = {
    "W2": r"$W_2$",
    "W3": r"$W_3$",
    "weighted_W2": r"Weighted $W_2$",
    "adaptive": r"Adaptive $D_{\mathcal{W}}$",
}
PLOT_ORDER = ["W2", "W3", "weighted_W2", "adaptive"]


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


def main() -> None:
    if not SOURCE_NPZ.exists():
        raise FileNotFoundError(f"Missing source data: {SOURCE_NPZ}")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    apply_science_style()

    with np.load(SOURCE_NPZ) as src:
        benchmark = src["benchmark_wealth"]
        payoffs = {k: src[f"optimal_{k}"] for k in PLOT_ORDER}

    n = len(benchmark)
    rng = np.random.default_rng(SAMPLE_SEED)
    idx = rng.choice(n, size=min(SAMPLE_SIZE, n), replace=False)

    rmses = {k: float(np.sqrt(np.mean((payoffs[k] - benchmark) ** 2))) for k in PLOT_ORDER}

    pd.DataFrame({
        "benchmark_terminal_wealth": benchmark[idx],
        "W2_optimal_terminal_wealth": payoffs["W2"][idx],
        "W3_optimal_terminal_wealth": payoffs["W3"][idx],
        "weighted_W2_optimal_terminal_wealth": payoffs["weighted_W2"][idx],
        "adaptive_optimal_terminal_wealth": payoffs["adaptive"][idx],
    }).to_csv(DATA_DIR / f"{SCRIPT_NAME}_plotted_points.csv", index=False, float_format="%.12g")

    fig, ax = plt.subplots(figsize=FIG_SIZE)

    lo = min(X_LIMITS[0], Y_LIMITS[0])
    hi = max(X_LIMITS[1], Y_LIMITS[1])
    ax.plot([lo, hi], [lo, hi], color=COLORS["equal"], lw=LINE_WIDTH, ls="--", zorder=2)

    for name in PLOT_ORDER:
        ax.scatter(
            benchmark[idx], payoffs[name][idx],
            s=MARKER_SIZE, alpha=SCATTER_ALPHA, linewidths=0,
            color=COLORS[name], rasterized=True, zorder=3,
        )

    ax.set_title(TITLE, loc="left")
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(Y_LABEL)
    ax.set_xlim(*X_LIMITS)
    ax.set_ylim(*Y_LIMITS)
    ax.xaxis.set_major_locator(FixedLocator(make_ticks(X_LIMITS, X_MAJOR_STEP)))
    ax.yaxis.set_major_locator(FixedLocator(make_ticks(Y_LIMITS, Y_MAJOR_STEP)))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.minorticks_off()
    ax.tick_params(axis="both", which="major", top=True, right=True, direction="in")
    ax.grid(False)

    handles = [Line2D([], [], linestyle="None") for _ in PLOT_ORDER]
    labels = [f"{DISPLAY_NAMES[name]}: {rmses[name]:.4f}" for name in PLOT_ORDER]
    leg = ax.legend(handles, labels, title=LEGEND_TITLE, loc=LEGEND_LOC,
                    ncol=2, frameon=True, handlelength=0, handletextpad=0.0,
                    borderaxespad=0.3, labelspacing=0.4)
    leg.get_title().set_color("black")
    for txt, name in zip(leg.get_texts(), PLOT_ORDER):
        txt.set_color(COLORS[name])

    fig.tight_layout(pad=0.8)

    stem = SCRIPT_NAME
    for ext in ('pdf',):
        out = PLOTS_DIR / f"{stem}.{ext}"
        if ext == "jpg":
            fig.savefig(out, format="jpg", dpi=450, bbox_inches="tight", pad_inches=0.08,
                        pil_kwargs={"quality": 95, "subsampling": 0})
        else:
            fig.savefig(out, format=ext, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

    params = {
        "n_full_scenarios": n,
        "n_plotted": int(len(idx)),
        "tracking_rmse": rmses,
        "colors": COLORS,
        "equal_terminal_wealth_line": "magenta dashed diagonal",
    }
    (DATA_DIR / f"{SCRIPT_NAME}_parameters.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    print("Saved combined Figure 4")


if __name__ == "__main__":
    main()
