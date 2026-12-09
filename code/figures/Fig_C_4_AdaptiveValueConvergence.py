"""Fig C 4 AdaptiveValueConvergence."""

from __future__ import annotations

import json
import math
from pathlib import Path
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter, LogFormatterMathtext
import numpy as np
import pandas as pd


ROOT_DIR = Path(os.environ.get('REPLICATION_FIGURE_DIR', Path(__file__).resolve().parent))
DATA_DIR = ROOT_DIR / "data"
PLOTS_DIR = ROOT_DIR / "plots"
FIGURE_NAME = Path(__file__).stem


EPSILON = 1.0 / 24.0
M0 = 0.5
M1 = 1.5
GRID_SIZES = np.array([16, 32, 64, 128, 256, 512, 1024], dtype=int)


FIG_SIZE = (3.0, 2.2)
MAIN_LINE_WIDTH = 1.0
REFERENCE_LINE_WIDTH = 1.0
MAIN_MARKER_SIZE = 3.5

COLORS = {
    "adaptive": "#FF0000" ,
    "reference": "#353935",
}

TITLE = "Adaptive value convergence"
X_LABEL = r"Number of quantile bins $N$"
Y_LABEL = "Absolute optimal value error"
LEGEND_LOC = "upper right"
LEGEND_NCOL = 1

X_LIMITS = (16, 1024)
X_MAJOR_TICKS = np.array([16, 32, 64, 128, 256, 512, 1024], dtype=float)
Y_LIMITS = (1e-7, 1e-3)
Y_MAJOR_TICKS = np.array([1e-7, 1e-6, 1e-5, 1e-4, 1e-3], dtype=float)


def apply_science_style() -> None:
    """Use SciencePlots if available, with the specified styling."""
    try:
        import scienceplots
        plt.style.use(["science", "no-latex"])
    except ImportError:
        plt.style.use("default")
        print("SciencePlots was not found; using matching manual serif settings.")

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


def adaptive_grid_risk_value(n: int) -> float:
    """Reproduce the analytical midpoint-grid adaptive optimum.

    The benchmark is q_B(u)=u, the distortion weight is gamma(u)=2u,
    and the stress profile is sqrt(3)*epsilon*u. The least favourable
    grid weights are clip(gamma, m0, M1) for this symmetric example.
    The adaptive norm weights the largest 50% of squared displacements.
    """
    u = (np.arange(n, dtype=float) + 0.5) / n
    gamma = 2.0 * u
    weights = np.clip(gamma, M0, M1)
    normalizer = np.mean(gamma**2 / weights)

    stress = math.sqrt(3.0) * EPSILON * u
    squared_stress_descending = np.sort(stress**2)[::-1]
    # Here (1-m0)/(M1-m0)=1/2, so the upper 50% is selected.
    worst_half_count = n // 2
    radius_squared = (
        M0 * np.mean(stress**2)
        + (M1 - M0) * np.sum(squared_stress_descending[:worst_half_count]) / n
    )
    radius = math.sqrt(radius_squared)
    displacement = radius * gamma / weights / math.sqrt(normalizer)
    terminal_quantiles = u + displacement
    return -float(np.mean(gamma * terminal_quantiles))


def calculate_results() -> tuple[pd.DataFrame, float]:
    """Calculate error against the closed-form continuous optimal value."""
    exact_value = -2.0 / 3.0 - EPSILON * math.sqrt(209.0) / 12.0
    computed = np.array([adaptive_grid_risk_value(int(n)) for n in GRID_SIZES])
    errors = np.abs(computed - exact_value)
    reference = errors[0] * (GRID_SIZES[0] / GRID_SIZES) ** 2

    result = pd.DataFrame({
        "N": GRID_SIZES,
        "grid_optimal_risk_value": computed,
        "continuous_optimal_risk_value": exact_value,
        "absolute_error": errors,
        "N_minus_2_reference": reference,
    })

    # Verify the endpoint errors reported in Table C.2.
    assert np.isclose(errors[0], 6.895078549e-4, rtol=2e-8)
    assert np.isclose(errors[-1], 1.683368592e-7, rtol=2e-7)
    return result, exact_value


def plot_convergence(data: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=FIG_SIZE)

    ax.plot(
        data["N"], data["absolute_error"],
        color=COLORS["adaptive"], linestyle="-", lw=MAIN_LINE_WIDTH,
        marker="o", markersize=MAIN_MARKER_SIZE,
        label="Adaptive value error",
    )
    ax.plot(
        data["N"], data["N_minus_2_reference"],
        color=COLORS["reference"], linestyle="--", lw=REFERENCE_LINE_WIDTH,
        label=r"Reference $N^{-2}$",
    )

    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=10)
    ax.set_xlim(*X_LIMITS)
    ax.set_ylim(*Y_LIMITS)
    ax.set_title(TITLE, loc="left")
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(Y_LABEL)

    ax.xaxis.set_major_locator(FixedLocator(X_MAJOR_TICKS))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.0f"))
    ax.yaxis.set_major_locator(FixedLocator(Y_MAJOR_TICKS))
    ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
    ax.minorticks_off()
    ax.tick_params(axis="both", which="major", direction="in", top=True, right=True)
    ax.grid(False)
    ax.legend(loc=LEGEND_LOC, ncol=LEGEND_NCOL, frameon=False,
              handlelength=2.2, borderaxespad=0.4)

    fig.tight_layout(pad=0.8)
    for extension in ('pdf',):
        destination = PLOTS_DIR / f"{FIGURE_NAME}.{extension}"
        if extension == "jpg":
            fig.savefig(destination, format="jpg", dpi=450,
                        bbox_inches="tight", pad_inches=0.08,
                        pil_kwargs={"quality": 95, "subsampling": 0})
        else:
            fig.savefig(destination, format=extension,
                        bbox_inches="tight", pad_inches=0.08)
        print(f"Saved {destination}")
    plt.close(fig)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    apply_science_style()

    data, exact_value = calculate_results()
    csv_destination = DATA_DIR / f"{FIGURE_NAME}.csv"
    data.to_csv(csv_destination, index=False, float_format="%.13g")

    parameters = {
        "source": "Appendix B.1 and Table B.1 in the portfolio manuscript",
        "benchmark": "q_B(u)=u",
        "distortion": "gamma(u)=2u",
        "epsilon": EPSILON,
        "adaptive_weight_lower_bound": M0,
        "adaptive_weight_upper_bound": M1,
        "continuous_exact_optimal_value": exact_value,
        "grid_sizes": GRID_SIZES.tolist(),
        "x_limits": list(X_LIMITS),
        "y_limits": list(Y_LIMITS),
    }
    (DATA_DIR / f"{FIGURE_NAME}_parameters.json").write_text(
        json.dumps(parameters, indent=2), encoding="utf-8"
    )

    plot_convergence(data)
    print(f"Saved data: {csv_destination}")
    print(data.to_string(index=False))


if __name__ == "__main__":
    main()
