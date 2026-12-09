from __future__ import annotations

"""Fig 2 OptimalTerminalWealthQuantiles."""

import json
from pathlib import Path
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm


ROOT_DIR = Path(os.environ.get('REPLICATION_FIGURE_DIR', Path(__file__).resolve().parent))
DATA_DIR = ROOT_DIR / "data"
PLOTS_DIR = ROOT_DIR / "plots"
FIGURE_NAME = Path(__file__).stem


COLOURS = {
    "benchmark": "#8A969E",
    "W2": "#000000",
    "W3": "#FF00FF",
    "weightedW2": "#FFA500",
    "adaptive": "#FF0000",
    "accent": "#00FFFF",
}
LINE_STYLES = {
    "benchmark": "--",
    "W2": "-",
    "W3": "--",
    "weightedW2": "-.",
    "adaptive": ":",
}
LINE_WIDTHS = {
    "benchmark": 1.25,
    "W2": 1.25,
    "W3": 1.25,
    "weightedW2": 1.25,
    "adaptive": 1.25,
}

PLOT_CONFIGS = {
    "4A": {
        "scenario": "down",
        "title": "Lower-tail stress calibration",
        "figsize": (3.5, 2.5),
        "x_limits": (0.0, 1.0),
        "x_major_step": 0.2,
        "y_limits": (0.70, 1.50),
        "y_major_step": 0.10,
        "x_label": "Benchmark percentile rank",
        "y_label": "Terminal wealth",
        "legend": True,
        "legend_loc": "upper left",
        "legend_bbox": None,
    },
    "4B": {
        "scenario": "broad",
        "title": "Broad stress calibration",
        "figsize": (3.5, 2.5),
        "x_limits": (0.0, 1.0),
        "x_major_step": 0.2,
        "y_limits": (0.70, 1.50),
        "y_major_step": 0.10,
        "x_label": "Benchmark percentile rank",
        "y_label": "Terminal wealth",
        "legend": True,
        "legend_loc": "upper left",
        "legend_bbox": None,
    },
}


SEED = 20261109
T = 1.0
RF = 0.025
MU = 0.075
SIGMA = 0.20
DELTA = 0.60
X0 = 1.0
ALPHA = 0.10
N_GRID = 60
U_GRID = (np.arange(N_GRID) + 0.5) / N_GRID
THETA = (MU - RF) / SIGMA
MB = np.log(X0) + (RF + DELTA * (MU - RF) - 0.5 * (DELTA * SIGMA) ** 2) * T
B = DELTA * SIGMA * np.sqrt(T)
Q_BENCHMARK = np.exp(MB + B * norm.ppf(U_GRID))
XI = np.exp(-RF * T - 0.5 * THETA ** 2 * T - THETA * np.sqrt(T) * norm.ppf(U_GRID))
BUDGET = float(np.mean(XI * Q_BENCHMARK))
GAMMA = (U_GRID <= ALPHA).astype(float) / ALPHA
WEIGHTED_W2_WEIGHTS = (1.0 + U_GRID) / 1.5
STRESS_LOWER_TAIL = Q_BENCHMARK * (1.0 - 0.05 * (1.0 - U_GRID))
STRESS_BROAD = Q_BENCHMARK * (1.0 - 0.03)
CALIBRATIONS = {
    "down": STRESS_LOWER_TAIL - Q_BENCHMARK,
    "broad": STRESS_BROAD - Q_BENCHMARK,
}
DISTANCE_ORDER = ["W2", "W3", "weightedW2", "adaptive"]
LEGEND_LABELS = {
    "benchmark": "Benchmark",
    "W2": r"$W_2$",
    "W3": r"$W_3$",
    "weightedW2": r"Weighted $W_2$",
    "adaptive": r"Adaptive $D_{\mathcal{W}}$",
}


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
        "axes.grid": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def figure_stem(panel_tag: str) -> str:
    return f"Fig_2{panel_tag[-1]}_OptimalTerminalWealthQuantiles"


def tick_values(limits: tuple[float, float], step: float) -> np.ndarray:
    start, end = limits
    count = int(round((end - start) / step))
    ticks = np.array([start + i * step for i in range(count + 1)], dtype=float)
    if abs(ticks[-1] - end) > 1e-10:
        ticks = np.append(ticks, end)
    return ticks



def payoff(u_values: np.ndarray, q: np.ndarray) -> np.ndarray:
    u_values = np.asarray(u_values)
    z_values = norm.ppf(np.clip(u_values, 1e-14, 1.0 - 1e-14))
    q_benchmark_values = np.exp(MB + B * z_values)
    q_interp = np.interp(u_values, U_GRID, q)
    return np.where(
        u_values < U_GRID[0],
        q_benchmark_values + q[0] - Q_BENCHMARK[0],
        np.where(u_values > U_GRID[-1], q_benchmark_values + q[-1] - Q_BENCHMARK[-1], q_interp),
    )


def build_quantile_profiles() -> dict:
    source = np.load(DATA_DIR / 'part7_solutions.npz')
    return {(scenario, name): source[f'{scenario}_{name}'] for scenario in CALIBRATIONS for name in DISTANCE_ORDER}


def save_panel_data(panel_tag: str, config: dict, u_plot: np.ndarray, q_benchmark_plot: np.ndarray, profiles: dict) -> Path:
    scenario = config["scenario"]
    df = pd.DataFrame({
        "u": u_plot,
        "benchmark": q_benchmark_plot,
        "W2": profiles[(scenario, "W2")],
        "W3": profiles[(scenario, "W3")],
        "weightedW2": profiles[(scenario, "weightedW2")],
        "adaptive": profiles[(scenario, "adaptive")],
    })
    out_csv = DATA_DIR / f"{figure_stem(panel_tag)}.csv"
    df.to_csv(out_csv, index=False, float_format="%.12g")
    return out_csv


def save_panel_parameters(panel_tag: str, config: dict) -> None:
    meta = {
        "figure": panel_tag,
        "title": config["title"],
        "scenario": config["scenario"],
        "model": {
            "T": T,
            "rf": RF,
            "mu": MU,
            "sigma": SIGMA,
            "delta": DELTA,
            "x0": X0,
            "alpha": ALPHA,
            "n_grid": N_GRID,
        },
        "plot_settings": {
            "figsize": list(config["figsize"]),
            "x_limits": list(config["x_limits"]),
            "y_limits": list(config["y_limits"]),
            "x_major_step": config["x_major_step"],
            "y_major_step": config["y_major_step"],
        },
    }
    (DATA_DIR / f"{figure_stem(panel_tag)}_parameters.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def plot_single_panel(panel_tag: str, config: dict, u_plot: np.ndarray, q_benchmark_plot: np.ndarray, profiles: dict) -> None:
    fig, ax = plt.subplots(figsize=config["figsize"])

    ax.plot(
        u_plot,
        q_benchmark_plot,
        label=LEGEND_LABELS["benchmark"],
        color=COLOURS["benchmark"],
        ls=LINE_STYLES["benchmark"],
        lw=LINE_WIDTHS["benchmark"],
    )

    for key in DISTANCE_ORDER:
        ax.plot(
            u_plot,
            profiles[(config["scenario"], key)],
            label=LEGEND_LABELS[key],
            color=COLOURS[key],
            ls=LINE_STYLES[key],
            lw=LINE_WIDTHS[key],
            solid_capstyle="round",
            dash_capstyle="round",
        )

    ax.set_title(config["title"], loc="left")
    ax.set_xlabel(config["x_label"])
    ax.set_ylabel(config["y_label"])
    ax.set_xlim(*config["x_limits"])
    ax.set_ylim(*config["y_limits"])

    ax.xaxis.set_major_locator(FixedLocator(tick_values(config["x_limits"], config["x_major_step"])))
    ax.yaxis.set_major_locator(FixedLocator(tick_values(config["y_limits"], config["y_major_step"])))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))

    ax.minorticks_off()
    ax.tick_params(axis="both", which="major", direction="in", top=True, right=True)
    ax.grid(False)

    if config.get("legend", True):
        legend_kwargs = dict(
            loc=config.get("legend_loc", "upper left"),
            ncol=2,
            frameon=False,
            columnspacing=1.0,
            handlelength=2.2,
            borderaxespad=0.3,
        )
        if config.get("legend_bbox") is not None:
            legend_kwargs["bbox_to_anchor"] = config.get("legend_bbox")
        ax.legend(**legend_kwargs)

    fig.tight_layout(pad=0.8)
    stem = figure_stem(panel_tag)
    for ext in ('pdf',):
        out_path = PLOTS_DIR / f"{stem}.{ext}"
        if ext == "jpg":
            fig.savefig(out_path, format="jpg", dpi=450, bbox_inches="tight", pad_inches=0.08,
                        pil_kwargs={"quality": 95, "subsampling": 0})
        else:
            fig.savefig(out_path, format=ext, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    apply_science_style()

    if (DATA_DIR / 'part7_solutions.npz').exists():
        solution_quantiles = build_quantile_profiles()
        u_plot = np.linspace(0.0, 1.0, 2001)
        q_benchmark_plot = np.exp(MB + B * norm.ppf(np.clip(u_plot, 1e-14, 1.0 - 1e-14)))
        smooth_profiles = {(scenario, name): payoff(u_plot, q) for (scenario, name), q in solution_quantiles.items()}
    else:
        panels = {cfg['scenario']: pd.read_csv(DATA_DIR / (figure_stem(tag) + '.csv')) for tag, cfg in PLOT_CONFIGS.items()}
        first = next(iter(panels.values()))
        u_plot = first['u'].to_numpy()
        q_benchmark_plot = first['benchmark'].to_numpy()
        smooth_profiles = {(scenario, name): frame[name].to_numpy() for scenario, frame in panels.items() for name in DISTANCE_ORDER}

    for panel_tag, config in PLOT_CONFIGS.items():
        save_panel_data(panel_tag, config, u_plot, q_benchmark_plot, smooth_profiles)
        save_panel_parameters(panel_tag, config)
        plot_single_panel(panel_tag, config, u_plot, q_benchmark_plot, smooth_profiles)
        print(f"Saved {figure_stem(panel_tag)}")


if __name__ == "__main__":
    main()
