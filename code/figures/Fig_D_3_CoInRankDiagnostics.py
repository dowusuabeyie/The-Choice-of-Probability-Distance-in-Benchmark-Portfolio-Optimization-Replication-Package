"""Fig D 3 CoInRankDiagnostics."""

from __future__ import annotations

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
SOURCE_NPZ = DATA_DIR / "pj_sircev_paths.npz"

FIG_SIZE = (2.5, 2.5)
COLORS = {"CoIn": "#FF00FF"}
SCATTER_SIZE = 1.5
SCATTER_ALPHA = 0.55
LEGEND_LOC = "upper right"
LEGEND_NCOL = 1
LEGEND_FRAMEON = False
LEGEND_LABEL = r"CoIn ($u_*=0.25$)"

SAMPLE_SIZE = 3500
SAMPLE_SEED = 1337
N_BINS = 40
COIN_THRESHOLD = 0.25

SETTINGS_B3A = {
    "title": "",
    "figsize": FIG_SIZE,
    "xlabel": r"$U_B$",
    "ylabel": r"$\widetilde{U}$",
    "xlim": (0.0, 1.0),
    "ylim": (0.0, 1.0),
    "x_major_step": 0.2,
    "y_major_step": 0.2,
    "x_tick_format": "%.1f",
    "y_tick_format": "%.1f",
    "legend": False,
}
SETTINGS_B3B = {
    "title": "",
    "figsize": FIG_SIZE,
    "legend_loc": "upper left",
    "xlabel": r"$U_B$",
    "ylabel": r"$V$",
    "xlim": (0.0, 1.0),
    "ylim": (0.0, 1.0),
    "x_major_step": 0.2,
    "y_major_step": 0.2,
    "x_tick_format": "%.1f",
    "y_tick_format": "%.1f",
    "legend": False,
}
SETTINGS_B3C = {
    "title": "",
    "figsize": FIG_SIZE,
    "xlabel": r"$\widetilde{U}$",
    "ylabel": r"$V$",
    "xlim": (0.0, 1.0),
    "ylim": (0.0, 1.0),
    "x_major_step": 0.2,
    "y_major_step": 0.2,
    "x_tick_format": "%.1f",
    "y_tick_format": "%.1f",
    "legend": False,
}
PANELS = {"B_3A": SETTINGS_B3A, "B_3B": SETTINGS_B3B, "B_3C": SETTINGS_B3C}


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


def make_ticks(bounds: tuple[float, float], step: float) -> np.ndarray:
    lo, hi = bounds
    count = int(round((hi - lo) / step))
    if count < 1 or not np.isclose(lo + count * step, hi, atol=1e-10):
        raise ValueError(f"Axis range {bounds} must use an integer number of steps {step}.")
    return np.linspace(lo, hi, count + 1)


def panel_filename(panel: str) -> str:
    return f"Fig_D_3{panel[-1]}_CoInRankDiagnostics"


def construct_coin_ranks(wealth: np.ndarray, sdf: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact rank-reconstruction steps used in figures_pj_enhanced.py."""
    if wealth.shape != sdf.shape:
        raise ValueError("Wealth and SDF arrays must have the same length.")
    n = len(wealth)
    ord_b = np.argsort(wealth, kind="stable")
    u_b = np.empty(n, dtype=float)
    u_b[ord_b] = (np.arange(n, dtype=float) + 0.5) / n

    v = u_b.copy()
    u_tilde = np.full(n, np.nan)
    for j in range(N_BINS):
        indices = np.where((u_b >= j / N_BINS) & (u_b < (j + 1) / N_BINS))[0]
        if indices.size == 0:
            continue
        order = np.argsort(sdf[indices], kind="stable")
        ranks = np.empty(len(indices), dtype=float)
        ranks[order] = (np.arange(len(indices), dtype=float) + 0.5) / len(indices)
        u_tilde[indices] = ranks
        if (j + 0.5) / N_BINS <= COIN_THRESHOLD:
            v[indices] = COIN_THRESHOLD * (1.0 - ranks)

    assert np.isfinite(u_tilde).all(), "Every state must receive a conditional SDF rank"
    assert np.array_equal(v[u_b >= COIN_THRESHOLD], u_b[u_b >= COIN_THRESHOLD])
    assert np.all((v[u_b < COIN_THRESHOLD] >= 0) & (v[u_b < COIN_THRESHOLD] <= COIN_THRESHOLD))
    return u_b, u_tilde, v


def original_sample_indices(n: int) -> np.ndarray:
    """Reproduce the manuscript's RNG stream before its Figure E sample."""
    rng = np.random.default_rng(SAMPLE_SEED)
    rng.choice(n, 7200, replace=False)
    return rng.choice(n, min(SAMPLE_SIZE, n), replace=False)


def make_panel(panel: str, xx: np.ndarray, yy: np.ndarray) -> None:
    settings = PANELS[panel]
    fig, ax = plt.subplots(figsize=settings["figsize"])
    ax.scatter(xx, yy, s=SCATTER_SIZE, alpha=SCATTER_ALPHA,
               c=COLORS["CoIn"], rasterized=True, linewidths=0, zorder=2)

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
        handle = Line2D([], [], marker=".", markersize=4.5, linestyle="None",
                        color=COLORS["CoIn"])
        ax.legend([handle], [LEGEND_LABEL], loc=settings.get("legend_loc", LEGEND_LOC),
                  ncol=LEGEND_NCOL, frameon=LEGEND_FRAMEON,
                  handletextpad=0.3, borderaxespad=0.3)

    fig.tight_layout(pad=0.8)
    stem = panel_filename(panel)
    for ext in ('pdf',):
        path = PLOTS_DIR / f"{stem}.{ext}"
        if ext == "jpg":
            fig.savefig(path, format="jpg", dpi=450, bbox_inches="tight", pad_inches=0.08,
                        pil_kwargs={"quality": 95, "subsampling": 0})
        else:
            fig.savefig(path, format=ext, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved {stem} (PDF, SVG, JPG)")


def main() -> None:
    if not SOURCE_NPZ.exists():
        raise FileNotFoundError(f"Missing original simulation data: {SOURCE_NPZ}")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    apply_science_style()
    with np.load(SOURCE_NPZ) as archive:
        wealth = archive["wealth"]
        sdf = archive["sdf"]
    u_b, u_tilde, v = construct_coin_ranks(wealth, sdf)
    sample = original_sample_indices(len(wealth))

    pd.DataFrame({
        "state_index": sample,
        "benchmark_rank_U_B": u_b[sample],
        "conditional_SDF_rank_U_tilde": u_tilde[sample],
        "CoIn_rank_V": v[sample],
    }).to_csv(DATA_DIR / "Fig_D_3_CoInRankDiagnostics_plotted_points.csv", index=False, float_format="%.14g")

    make_panel("B_3A", u_b[sample], u_tilde[sample])
    make_panel("B_3B", u_b[sample], v[sample])
    make_panel("B_3C", u_tilde[sample], v[sample])
    print("Used original 50,000-state SIR--CEV simulation and 3,500 sampled states.")


if __name__ == "__main__":
    main()
