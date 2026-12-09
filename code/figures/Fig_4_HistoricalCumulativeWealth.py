from __future__ import annotations

from pathlib import Path
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np
import pandas as pd

ROOT_DIR = Path(os.environ.get('REPLICATION_FIGURE_DIR', Path(__file__).resolve().parent))
DATA_DIR = ROOT_DIR / "data"
PLOTS_DIR = ROOT_DIR / "plots"
SOURCE_CSV = DATA_DIR / "Fig_4_HistoricalCumulativeWealth_source.csv"

FIG_SIZE = (3.5, 2.5)
LINE_WIDTHS = {
    "Market": 1.0,
    "W2": 1.25,
    "W3": 1.25,
    "Weighted W2": 1.25,
    "Adaptive": 1.25,
}
LINE_STYLES = {
    "Market": "-",
    "W2": "-",
    "W3": "-",
    "Weighted W2": "-",
    "Adaptive": "-",
}
COLORS = {
    "Market": "#000000",
    "W2": "#FF00FF",
    "W3": "#FFA500",
    "Weighted W2": "#0000FF",
    "Adaptive": "#FF0000",
}
DISPLAY_NAMES = {
    "Market": "Benchmark",
    "W2": r"$W_2$",
    "W3": r"$W_3$",
    "Weighted W2": r"Weighted $W_2$",
    "Adaptive": r"Adaptive $D_{\mathcal{W}}$",
}
SERIES_ORDER = ["Market", "W2", "W3", "Weighted W2", "Adaptive"]
LEGEND_LOC = "upper left"
LEGEND_NCOL = 2
LEGEND_FRAMEON = True
Y_LABEL =  r"Wealth $X_t$ (log scale)"
X_LABEL = ""

Y_LIMITS = (0.5, 10.0)
Y_TICK_COUNT = 9
Y_MAJOR_TICKS = np.geomspace(Y_LIMITS[0], Y_LIMITS[1], Y_TICK_COUNT)

PLOT_CONFIGS = {
    "Ten industries": {
        "stem": "Fig_4A_HistoricalCumulativeWealth",
        "title": "US 10 industry portfolios",
    },
    "Six size/value": {
        "stem": "Fig_4B_HistoricalCumulativeWealth",
        "title": "US 6 size and book-to-market equity portfolios",
    },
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
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.grid": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def date_ticks(dates: pd.DatetimeIndex) -> tuple[list[pd.Timestamp], list[str]]:
    years = [2000, 2004, 2008, 2012, 2016, 2020, 2024, 2026]
    tick_dates, tick_labels = [], []
    for year in years:
        month = 1 if year < 2026 else 9
        ts = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
        if dates.min() <= ts <= dates.max():
            tick_dates.append(ts)
            tick_labels.append(str(year))
    return tick_dates, tick_labels


def one_decimal_formatter(value: float, _pos: int) -> str:
    return f"{value:.1f}"


def build_wealth_series(df: pd.DataFrame, universe: str) -> tuple[pd.DatetimeIndex, dict[str, np.ndarray]]:
    sub = df[(df["universe"] == universe) & (df["calibration"] == "broad")].copy()
    if sub.empty:
        raise ValueError(f"No data found for universe {universe!r}.")

    base = sub[sub["distance"] == "W2"].sort_values("month").copy()
    dates = pd.PeriodIndex(base["month"], freq="M").to_timestamp(how="end")
    initial_date = dates[0] - pd.offsets.MonthEnd(1)
    plot_dates = pd.DatetimeIndex([initial_date, *dates])

    series = {}
    market_returns = base["benchmark_return"].to_numpy(dtype=float)
    series["Market"] = np.r_[1.0, np.cumprod(1.0 + market_returns)]
    for name in ["W2", "W3", "Weighted W2", "Adaptive"]:
        z = sub[sub["distance"] == name].sort_values("month")
        returns = z["net_return"].to_numpy(dtype=float)
        series[name] = np.r_[1.0, np.cumprod(1.0 + returns)]
    return plot_dates, series


def save_plot(fig: plt.Figure, stem: str) -> None:
    for ext in ('pdf',):
        out = PLOTS_DIR / f"{stem}.{ext}"
        if ext == "jpg":
            fig.savefig(out, format="jpg", dpi=450, bbox_inches="tight", pad_inches=0.08,
                        pil_kwargs={"quality": 95, "subsampling": 0})
        else:
            fig.savefig(out, format=ext, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def make_plot(universe: str, dates: pd.DatetimeIndex, series: dict[str, np.ndarray]) -> None:
    cfg = PLOT_CONFIGS[universe]
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    for name in SERIES_ORDER:
        ax.plot(dates, series[name], color=COLORS[name], lw=LINE_WIDTHS[name],
                ls=LINE_STYLES[name], label=DISPLAY_NAMES[name],
                zorder=3 if name != "Market" else 2)

    ax.set_title(cfg["title"], loc="left")
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(Y_LABEL)
    ax.set_yscale("log")
    ax.set_ylim(*Y_LIMITS)
    ax.yaxis.set_major_locator(FixedLocator(Y_MAJOR_TICKS))

    tick_dates, tick_labels = date_ticks(dates)
    ax.xaxis.set_major_locator(FixedLocator([d.toordinal() for d in tick_dates]))
    ax.set_xticks(tick_dates)
    ax.set_xticklabels(tick_labels)

    ax.yaxis.set_major_formatter(FuncFormatter(one_decimal_formatter))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_locator(NullLocator())
    ax.minorticks_off()
    ax.tick_params(axis="both", which="major", top=True, right=True, direction="in")
    ax.grid(False)
    ax.set_axisbelow(True)
    ax.legend(loc=LEGEND_LOC, ncol=LEGEND_NCOL, frameon=LEGEND_FRAMEON,
              borderaxespad=0.3, labelspacing=0.35, columnspacing=0.9)

    fig.tight_layout(pad=0.8)
    save_plot(fig, cfg["stem"])


def save_plot_data(dates: pd.DatetimeIndex, ten_series: dict[str, np.ndarray], six_series: dict[str, np.ndarray]) -> None:
    out = pd.DataFrame({"date": dates.strftime("%Y-%m-%d")})
    for prefix, series in [("ten_industries", ten_series), ("six_size_value", six_series)]:
        for name in SERIES_ORDER:
            key = name.lower().replace(" ", "_")
            out[f"{prefix}_{key}"] = series[name]
    out.to_csv(DATA_DIR / "Fig_4_HistoricalCumulativeWealth_plotted_series.csv", index=False)


if __name__ == "__main__":
    if not SOURCE_CSV.exists():
        raise FileNotFoundError(f"Missing source data file: {SOURCE_CSV}")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    apply_science_style()
    df = pd.read_csv(SOURCE_CSV)
    dates_ten, series_ten = build_wealth_series(df, "Ten industries")
    dates_six, series_six = build_wealth_series(df, "Six size/value")
    make_plot("Ten industries", dates_ten, series_ten)
    make_plot("Six size/value", dates_six, series_six)
    save_plot_data(dates_ten, series_ten, series_six)
    print("Saved Figure 4A and Figure 4B.")
