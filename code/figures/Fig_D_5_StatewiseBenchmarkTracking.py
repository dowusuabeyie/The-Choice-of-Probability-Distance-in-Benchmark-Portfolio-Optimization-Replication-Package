"""Fig D 5 StatewiseBenchmarkTracking."""

from __future__ import annotations

import json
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
SOURCE_NPZ = DATA_DIR / "Fig_D_4_StatewiseBenchmarkTracking_source.npz"


def panel_filename(panel: str) -> str:
    return f"Fig_D_5{panel[-1]}_StatewiseBenchmarkTracking"


COLORS = {
    "equal": "#000000",
    "W2":  "#FF00FF",
    "W3":  "#FFA500",
    "weighted_W2": "#0000FF",
    "adaptive": "#FF0000",
}
MARKER_SIZE = 1.6
MARKER_ALPHA = 0.24
EQUALITY_LINE_WIDTH = 1.25
EQUALITY_LINE_STYLE = "--"
SAMPLE_SIZE = 7200
SAMPLE_SEED = 1337
FIGSIZE = (3.5, 2.5)

SETTINGS_4A = {
    "distance": "W2",
    "title": r"$W_2$",
    "figsize": FIGSIZE,
    "xlim": (0.0, 4.0),
    "ylim": (0.0, 4.0),
    "x_major_step": 0.5,
    "y_major_step": 0.5,
    "x_tick_format": "%.1f",
    "y_tick_format": "%.1f",
    "xlabel": r"Benchmark terminal wealth $X_T^B$",
    "ylabel": r"Optimal terminal wealth $X_T^*$",
    "rmse_position": (0.04, 0.94),
}

SETTINGS_4B = {
    "distance": "W3",
    "title": r"$W_3$",
    "figsize": FIGSIZE,
    "xlim": (0.0, 4.0),
    "ylim": (0.0, 4.0),
    "x_major_step": 0.5,
    "y_major_step": 0.5,
    "x_tick_format": "%.1f",
    "y_tick_format": "%.1f",
    "xlabel": r"Benchmark terminal wealth $X_T^B$",
    "ylabel": r"Optimal terminal wealth $X_T^*$",
    "rmse_position": (0.04, 0.94),
}

SETTINGS_4C = {
    "distance": "weighted_W2",
    "title": r"Weighted $W_2$",
    "figsize": FIGSIZE,
    "xlim": (0.0, 4.0),
    "ylim": (0.0, 4.0),
    "x_major_step": 0.5,
    "y_major_step": 0.5,
    "x_tick_format": "%.1f",
    "y_tick_format": "%.1f",
    "xlabel": r"Benchmark terminal wealth $X_T^B$",
    "ylabel": r"Optimal terminal wealth $X_T^*$",
    "rmse_position": (0.04, 0.94),
}

SETTINGS_4D = {
    "distance": "adaptive",
    "title": r"Adaptive $D_{\mathcal{W}}$",
    "figsize": FIGSIZE,
    "xlim": (0.0, 4.0),
    "ylim": (0.0, 4.0),
    "x_major_step": 0.5,
    "y_major_step": 0.5,
    "x_tick_format": "%.1f",
    "y_tick_format": "%.1f",
    "xlabel": r"Benchmark terminal wealth $X_T^B$",
    "ylabel": r"Optimal terminal wealth $X_T^*$",
    "rmse_position": (0.04, 0.94),
}

PANEL_SETTINGS = {
    "4A": SETTINGS_4A,
    "4B": SETTINGS_4B,
    "4C": SETTINGS_4C,
    "4D": SETTINGS_4D,
}


def apply_science_style() -> None:
    try:
        import scienceplots
        plt.style.use(["science", "no-latex"])
    except ImportError:
        plt.style.use("default")
        print("SciencePlots was not found; using the matching manual serif style.")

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
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.grid": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def make_ticks(bounds: tuple[float, float], step: float) -> np.ndarray:
    lower, upper = bounds
    count = int(round((upper - lower) / step))
    if count < 1 or not np.isclose(lower + count * step, upper, atol=1e-10):
        raise ValueError(f"Axis endpoints {bounds} must be multiples of step {step}.")
    return np.linspace(lower, upper, count + 1)


def plot_panel(panel_tag: str, config: dict, benchmark: np.ndarray, payoff: np.ndarray, selected: np.ndarray, rmse: float) -> None:
    fig, ax = plt.subplots(figsize=config["figsize"])

    diag_lo = min(config["xlim"][0], config["ylim"][0])
    diag_hi = max(config["xlim"][1], config["ylim"][1])
    ax.plot(
        [diag_lo, diag_hi], [diag_lo, diag_hi],
        ls=EQUALITY_LINE_STYLE, lw=EQUALITY_LINE_WIDTH,
        color=COLORS["equal"], zorder=2,
    )

    ax.scatter(
        benchmark[selected], payoff[selected],
        s=MARKER_SIZE, alpha=MARKER_ALPHA,
        color=COLORS[config["distance"]], linewidths=0,
        rasterized=True, zorder=3,
    )

    ax.set_title(config["title"], loc="left")
    ax.set_xlabel(config["xlabel"])
    ax.set_ylabel(config["ylabel"])
    ax.set_xlim(*config["xlim"])
    ax.set_ylim(*config["ylim"])
    ax.xaxis.set_major_locator(FixedLocator(make_ticks(config["xlim"], config["x_major_step"])))
    ax.yaxis.set_major_locator(FixedLocator(make_ticks(config["ylim"], config["y_major_step"])))
    ax.xaxis.set_major_formatter(FormatStrFormatter(config["x_tick_format"]))
    ax.yaxis.set_major_formatter(FormatStrFormatter(config["y_tick_format"]))
    ax.minorticks_off()
    ax.tick_params(axis="both", which="major", top=True, right=True, direction="in")
    ax.grid(False)

    ax.text(
        *config["rmse_position"], f"RMSE = {rmse:.4f}",
        transform=ax.transAxes, ha="left", va="top",
        fontsize=8,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1.0),
    )

    fig.tight_layout(pad=0.8)
    filename = panel_filename(panel_tag)
    for ext in ('pdf',):
        file_path = PLOTS_DIR / f"{filename}.{ext}"
        if ext == "jpg":
            fig.savefig(file_path, format="jpg", dpi=450,
                        bbox_inches="tight", pad_inches=0.08,
                        pil_kwargs={"quality": 95, "subsampling": 0})
        else:
            fig.savefig(file_path, format=ext,
                        bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def main() -> None:
    if not SOURCE_NPZ.exists():
        raise FileNotFoundError(
            f"Missing original results: {SOURCE_NPZ}\n"
            "Run reproduce.py to prepare figure inputs."
        )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    apply_science_style()

    with np.load(SOURCE_NPZ) as source:
        benchmark = source["benchmark_wealth"]
        payoffs = {key: source[f"optimal_{key}"] for key in ("W2", "W3", "weighted_W2", "adaptive")}

    n = len(benchmark)
    if any(len(x) != n for x in payoffs.values()):
        raise ValueError("Different sample sizes in the original statewise data.")

    selected = np.random.default_rng(SAMPLE_SEED).choice(n, size=min(SAMPLE_SIZE, n), replace=False)

    data = pd.DataFrame({
        "benchmark_terminal_wealth": benchmark[selected],
        "W2_optimal_terminal_wealth": payoffs["W2"][selected],
        "W3_optimal_terminal_wealth": payoffs["W3"][selected],
        "weighted_W2_optimal_terminal_wealth": payoffs["weighted_W2"][selected],
        "adaptive_optimal_terminal_wealth": payoffs["adaptive"][selected],
    })
    data.to_csv(DATA_DIR / f"{SCRIPT_NAME}_plotted_points.csv", index=False, float_format="%.12g")

    result_info = {
        "n_full_scenarios": n,
        "n_plotted": len(selected),
        "source": "Saved SIR--CEV benchmark and CoIn-coupled optimal terminal wealth",
        "tracking_rmse": {},
        "colors": COLORS,
        "titles": {panel: cfg["title"] for panel, cfg in PANEL_SETTINGS.items()},
    }
    for panel_tag, config in PANEL_SETTINGS.items():
        name = config["distance"]
        rmse = float(np.sqrt(np.mean((payoffs[name] - benchmark) ** 2)))
        result_info["tracking_rmse"][name] = rmse
        plot_panel(panel_tag, config, benchmark, payoffs[name], selected, rmse)
        print(f"Saved {panel_filename(panel_tag)}: RMSE = {rmse:.4f}")

    (DATA_DIR / f"{SCRIPT_NAME}_parameters.json").write_text(json.dumps(result_info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
