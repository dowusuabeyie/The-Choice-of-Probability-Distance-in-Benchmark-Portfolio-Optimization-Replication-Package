"""Fig C 3 OptimalWealthDisplacements."""

from __future__ import annotations

import json
import math
from pathlib import Path
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd


ROOT_DIR = Path(os.environ.get('REPLICATION_FIGURE_DIR', Path(__file__).resolve().parent))
DATA_DIR = ROOT_DIR / "data"
PLOTS_DIR = ROOT_DIR / "plots"
FIGURE_NAME = Path(__file__).stem

EPSILON = 1.0 / 24.0
NUMBER_OF_POINTS = 2001

COLOURS = {
    "W2": "#000000",
    "W3": "#FF00FF",
    "weighted_W2": "#FFA500",
    "adaptive": "#FF0000",
    "cyan": "#00FFFF",
}
LINE_STYLES = {
    "W2": "-",
    "W3": "--",
    "weighted_W2": "-.",
    "adaptive": ":",
}


FIG_SIZE = (4.0, 2.8)
CURVE_LINE_WIDTH = 1.25
X_LIMITS = (0.0, 1.0)
X_MAJOR_STEP = 0.2
Y_LIMITS = (0.0, 0.08)
Y_MAJOR_STEP = 0.01


def endpoint_ticks(limits: tuple[float, float], step: float) -> np.ndarray:
    """Return major ticks including both endpoints exactly."""
    lower, upper = limits
    if upper <= lower or step <= 0:
        raise ValueError("Axis limits and major tick step must be positive and ordered.")
    n = int(round((upper - lower) / step))
    if n < 1 or not np.isclose((upper - lower) / n, step, rtol=1e-9):
        raise ValueError("Choose limits whose span is a multiple of the major step.")
    return np.linspace(lower, upper, n + 1)


def apply_science_style() -> None:
    """SciencePlots styling, followed by the author's plot preferences."""
    try:
        import scienceplots
        plt.style.use(["science", "no-latex"])
    except ImportError:
        plt.style.use("default")
        print("SciencePlots not found; using the same manual serif style.")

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
        "xtick.top": True,
        "ytick.right": True,
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
        "lines.linewidth": CURVE_LINE_WIDTH,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.grid": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def exact_displacements(u: np.ndarray) -> tuple[dict[str, np.ndarray], dict]:
    """The exact continuous formulas; no simulation or fitted values.

    For W_p, maximise the integral of gamma(u)*d(u) under an L^p radius.
    For weighted W2, use w(u)=1+u.
    The adaptive optimal displacement is piecewise, as proved in the paper.
    """
    eps = EPSILON

    # Radii corresponding to d_0(u) = sqrt(3)*eps*u.
    radii = {
        "W2": eps,
        "W3": eps * math.sqrt(3.0) / (4.0 ** (1.0 / 3.0)),
        "weighted_W2": eps * math.sqrt(7.0 / 4.0),
        "adaptive": eps * math.sqrt(11.0 / 8.0),
    }

    # W2: gamma(u) = 2u, ||gamma||_2 = sqrt(4/3).
    w2 = math.sqrt(3.0) * eps * u

    # W3: d(u) = r_3*sqrt(gamma(u)) / (integral gamma^1.5)^(1/3).
    gamma = 2.0 * u
    gamma_3half_integral = 2.0 ** 1.5 * 2.0 / 5.0
    w3 = radii["W3"] * np.sqrt(gamma) / (gamma_3half_integral ** (1.0 / 3.0))

    # Weighted W2: w(u)=1+u, integral gamma^2/w = 4 ln(2)-2.
    weight = 1.0 + u
    weighted_normalizer = math.sqrt(4.0 * math.log(2.0) - 2.0)
    weighted_w2 = radii["weighted_W2"] * (gamma / weight) / weighted_normalizer

    # Adaptive: capped optimal weight, m0=1/2, M0=3/2, A=19/18.
    shape = np.where(u <= 0.25, 4.0 * u,
                     np.where(u < 0.75, 1.0, (4.0 / 3.0) * u))
    adaptive = radii["adaptive"] * shape / math.sqrt(19.0 / 18.0)

    return {
        "W2": w2,
        "W3": w3,
        "weighted_W2": weighted_w2,
        "adaptive": adaptive,
    }, radii


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    apply_science_style()

    u = np.linspace(0.0, 1.0, NUMBER_OF_POINTS, dtype=float)
    displacement, radii = exact_displacements(u)

    data = pd.DataFrame({
        "u": u,
        "q_B": u,
        "reference_stress_displacement": math.sqrt(3.0) * EPSILON * u,
        "W2_displacement": displacement["W2"],
        "W3_displacement": displacement["W3"],
        "weighted_W2_displacement": displacement["weighted_W2"],
        "adaptive_displacement": displacement["adaptive"],
        "W2_terminal_wealth": u + displacement["W2"],
        "W3_terminal_wealth": u + displacement["W3"],
        "weighted_W2_terminal_wealth": u + displacement["weighted_W2"],
        "adaptive_terminal_wealth": u + displacement["adaptive"],
    })
    csv_path = DATA_DIR / f"{FIGURE_NAME}.csv"
    data.to_csv(csv_path, index=False, float_format="%.12g")

    parameters = {
        "figure": "Exact optimal wealth displacements for four distance specifications",
        "benchmark_quantile": "q_B(u)=u",
        "distortion_weight": "gamma(u)=2*u",
        "conditional_pricing_kernel": "xi_C(u)=9/8-u/4",
        "budget": "7/12",
        "calibrating_stress": "d_0(u)=sqrt(3)*epsilon*u",
        "epsilon": EPSILON,
        "calibrated_radii": radii,
        "weighted_W2_weight": "w(u)=1+u",
        "adaptive_weights": "m0=1/2, M0=3/2",
        "n_plot_points": NUMBER_OF_POINTS,
    }
    (DATA_DIR / f"{FIGURE_NAME}_parameters.json").write_text(
        json.dumps(parameters, indent=2), encoding="utf-8"
    )

    fig, ax = plt.subplots(figsize=FIG_SIZE)
    for key, label in (
        ("W2", r"$W_2$"),
        ("W3", r"$W_3$"),
        ("weighted_W2", r"Weighted $W_2$"),
        ("adaptive", r"Adaptive $D_{\mathcal{W}}$"),
    ):
        ax.plot(
            u, displacement[key], label=label,
            color=COLOURS[key], ls=LINE_STYLES[key], lw=CURVE_LINE_WIDTH,
            solid_capstyle="round", dash_capstyle="round",
        )

    # The first and last major tick always coincide with the axis endpoints.
    ax.set_xlim(*X_LIMITS)
    ax.set_ylim(*Y_LIMITS)
    ax.set_xticks(endpoint_ticks(X_LIMITS, X_MAJOR_STEP))
    ax.set_yticks(endpoint_ticks(Y_LIMITS, Y_MAJOR_STEP))
    ax.set_xlabel(r"Benchmark quantile rank $u$")
    ax.set_ylabel(r"Optimal wealth displacement $q^{*}(u)-q_B(u)$")
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    ax.minorticks_off()
    ax.tick_params(axis="both", which="major", direction="in",
                   top=True, bottom=True, left=True, right=True,
                   labeltop=False, labelright=False)
    ax.tick_params(axis="both", which="minor",
                   top=False, bottom=False, left=False, right=False)
    for spine in ax.spines.values():
        spine.set_visible(True)
    ax.grid(False)
    ax.legend(loc="upper left", ncol=2, frameon=False,
              columnspacing=1.4, handlelength=2.4,
              borderaxespad=0.5)

    fig.tight_layout(pad=0.8)
    for ext in ('pdf',):
        dest = PLOTS_DIR / f"{FIGURE_NAME}.{ext}"
        if ext == "jpg":
            fig.savefig(dest, format="jpg", dpi=450,
                        bbox_inches="tight", pad_inches=0.08,
                        pil_kwargs={"quality": 95, "subsampling": 0})
        else:
            fig.savefig(dest, format=ext, bbox_inches="tight",
                        pad_inches=0.08)
        print(f"Saved figure: {dest}")
    plt.close(fig)
    print(f"Saved numerical data: {csv_path}")
    print("Calibrated radii:", ", ".join(f"{k}={v:.6f}" for k, v in radii.items()))


if __name__ == "__main__":
    main()
