from __future__ import annotations
"""Fig 1 DistancePanels."""

from pathlib import Path
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter, MaxNLocator

ROOT_DIR = Path(os.environ.get('REPLICATION_FIGURE_DIR', Path(__file__).resolve().parent))
PLOTS_DIR = ROOT_DIR / 'plots'

COLORS = {
    'W2': '#000000',
    'W3': '#0000FF',
    'weightedW2': '#FFA500',
    'adaptive': '#FF0000',
    'benchmark': '#000000',
    'quantile_guide': '#FF00FF',
}


EXPORT_FORMATS = ('pdf',)
JPG_DPI = 450
SHOW_GRID = False
TOP_RIGHT_TICKS = True

N_GRID = 600
DELTA_COEF_LINEAR = 0.020
DELTA_COEF_SINE = 0.035


QUANTILE_CONFIG = {
    'stem': 'Fig_1A_QuantileComparison',
    'figsize': (2.5, 2.5),
    'title': '',
    'x_label': r'Quantile level $u$',
    'y_label': r'Terminal wealth quantile',
    'legend_labels': {
        'benchmark': r'Benchmark $q_B$',
        'candidate': r'Candidate $q$',
    },
    'legend_loc': 'upper left',
    'legend_frameon': False,
    'x_lim': (0.0, 1.0),
    'y_lim': (0.0, 1.0),
    'x_ticks': [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    'y_ticks': [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    'benchmark_lw': 1.05,
    'candidate_lw': 1.05,
    'guide_lw': 0.45,
    'guide_stride': 32,
    'guide_start': 18,
    'fill_alpha': 0.17,
    'pad_inches': 0.08,
}

PENALTY_CONFIG = {
    'stem': 'Fig_1B_PenaltyShare_Combined',
    'figsize': (2.5, 2.5),
    'title': '',
    'x_label': r'Quantile level $u$',
    'y_label': 'Penalty share',
    'legend_labels': {
        'W2': r'$W_2$',
        'W3': r'$W_3$',
        'weightedW2': r'Weighted $W_2$',
        'adaptive': r'Adaptive $D_W$',
    },
    'legend_loc': 'upper right',
    'legend_frameon': False,
    'x_lim': (0.0, 1.0),
    'y_lim': None,
    'x_ticks': [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    'y_ticks': None,
    'W2_lw': 1.00,
    'W3_lw': 1.00,
    'weightedW2_lw': 1.00,
    'adaptive_lw': 1.00,
    'W2_ls': '--',
    'W3_ls': '-',
    'weightedW2_ls': '-',
    'adaptive_ls': '-',
    'pad_inches': 0.08,
}


def apply_style() -> None:
    try:
        import scienceplots
        plt.style.use(['science', 'no-latex'])
    except ImportError:
        plt.style.use('default')
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['STIXGeneral', 'Times New Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 9,
        'axes.labelsize': 9,
        'axes.titlesize': 9,
        'legend.fontsize': 8,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'axes.linewidth': 0.8,
        'axes.edgecolor': 'black',
        'axes.labelcolor': 'black',
        'xtick.color': 'black',
        'ytick.color': 'black',
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'xtick.major.size': 3,
        'ytick.major.size': 3,
        'axes.grid': False,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
    })


def set_ticks(ax, x_ticks=None, y_ticks=None, x_lim=None, y_lim=None):
    if x_lim is not None:
        ax.set_xlim(*x_lim)
    if y_lim is not None:
        ax.set_ylim(*y_lim)
    if x_ticks is not None:
        ax.xaxis.set_major_locator(FixedLocator(x_ticks))
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    if y_ticks is not None:
        ax.yaxis.set_major_locator(FixedLocator(y_ticks))
        if all(abs(float(y) - round(float(y))) < 1e-10 for y in y_ticks):
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.0f'))
        elif all(abs(5.0 * float(y) - round(5.0 * float(y))) < 1e-10 for y in y_ticks):
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        else:
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.minorticks_off()
    ax.tick_params(axis='both', which='major', top=TOP_RIGHT_TICKS, right=TOP_RIGHT_TICKS, direction='in')
    ax.grid(SHOW_GRID)


def nice_upper_edge(ymax: float) -> float:
    if ymax <= 1.2:
        return 1.2
    if ymax <= 2.0:
        return 2.0
    if ymax <= 3.0:
        return 3.0
    if ymax <= 4.0:
        return 4.0
    return float(np.ceil(ymax))


def nice_y_ticks(ymax: float):
    upper = nice_upper_edge(ymax)
    if upper <= 1.2:
        step = 0.2
    elif upper <= 2.0:
        step = 0.5
    elif upper <= 4.0:
        step = 1.0
    else:
        step = max(1.0, upper / 4.0)
    ticks = np.arange(0.0, upper + 0.5 * step, step)
    return upper, ticks.tolist()


def save_figure(fig: plt.Figure, stem: str, pad_inches: float) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    for ext in EXPORT_FORMATS:
        out = PLOTS_DIR / f'{stem}.{ext}'
        kwargs = {'bbox_inches': 'tight', 'pad_inches': pad_inches, 'format': ext}
        if ext == 'jpg':
            kwargs.update({'dpi': JPG_DPI, 'pil_kwargs': {'quality': 95, 'subsampling': 0}})
        fig.savefig(out, **kwargs)
    plt.close(fig)
    print(f'Saved {stem}')


def build_common_quantiles(n=N_GRID):
    u = (np.arange(n) + 0.5) / n
    q_b = u.copy()
    delta = DELTA_COEF_LINEAR * u + DELTA_COEF_SINE * np.sin(2.0 * np.pi * u)
    q = q_b + delta
    assert np.min(np.diff(q)) > 0 and np.min(q) >= 0
    return u, q_b, q, delta


def normalized_penalty_share(delta: np.ndarray, name: str) -> np.ndarray:
    base = np.abs(delta) ** 2
    u = (np.arange(delta.size) + 0.5) / delta.size
    if name == 'W2':
        contribution = base
    elif name == 'W3':
        contribution = np.abs(delta) ** 3
    elif name == 'weightedW2':
        contribution = (1.0 + u) * base
    elif name == 'adaptive':
        threshold = np.partition(base, delta.size // 2)[delta.size // 2]
        top = base >= threshold
        assert np.sum(top) == delta.size // 2
        adaptive_weight = np.where(top, 1.5, 0.5)
        contribution = adaptive_weight * base
    else:
        raise KeyError(name)
    return contribution / np.mean(contribution)


def make_quantile_plot(u, q_b, q, cfg):
    fig, ax = plt.subplots(figsize=cfg['figsize'])
    if cfg['title']:
        ax.set_title(cfg['title'], loc='left', pad=6)
    ax.plot(u, q_b, color=COLORS['benchmark'], lw=cfg['benchmark_lw'], ls='--',
            label=cfg['legend_labels']['benchmark'])
    ax.plot(u, q, color=COLORS['quantile_guide'], lw=cfg['candidate_lw'],
            label=cfg['legend_labels']['candidate'])
    ax.fill_between(u, q_b, q, color=COLORS['quantile_guide'], alpha=cfg['fill_alpha'], lw=0)
    start = cfg['guide_start']
    stride = cfg['guide_stride']
    for i in np.arange(start, len(u) - start, stride):
        ax.plot([u[i], u[i]], [q_b[i], q[i]], color=COLORS['quantile_guide'],
                lw=cfg['guide_lw'], alpha=0.65)
    ax.set_xlabel(cfg['x_label'])
    ax.set_ylabel(cfg['y_label'])
    set_ticks(ax, cfg['x_ticks'], cfg['y_ticks'], cfg['x_lim'], cfg['y_lim'])
    ax.legend(loc=cfg['legend_loc'], frameon=cfg['legend_frameon'])
    fig.tight_layout(pad=0.45)
    save_figure(fig, cfg['stem'], cfg['pad_inches'])


def make_combined_penalty_plot(u, shares: dict[str, np.ndarray], cfg):
    fig, ax = plt.subplots(figsize=cfg['figsize'])
    if cfg['title']:
        ax.set_title(cfg['title'], loc='left', pad=6)

    for name in ['W2', 'W3', 'weightedW2', 'adaptive']:
        ax.plot(
            u,
            shares[name],
            color=COLORS[name],
            lw=cfg[f'{name}_lw'],
            ls=cfg[f'{name}_ls'],
            label=cfg['legend_labels'][name],
        )

    ax.set_xlabel(cfg['x_label'])
    ax.set_ylabel(cfg['y_label'])
    ymax = float(max(np.max(arr) for arr in shares.values()))
    if cfg['y_lim'] is not None:
        y_lim = cfg['y_lim']
        y_ticks = cfg['y_ticks']
    else:
        upper, y_ticks = nice_y_ticks(ymax)
        y_lim = (0.0, upper)
    set_ticks(ax, cfg['x_ticks'], y_ticks, cfg['x_lim'], y_lim)
    ax.legend(loc=cfg['legend_loc'], frameon=cfg['legend_frameon'])
    fig.tight_layout(pad=0.45)
    save_figure(fig, cfg['stem'], cfg['pad_inches'])


def main() -> None:
    apply_style()
    u, q_b, q, delta = build_common_quantiles()
    shares = {
        'W2': normalized_penalty_share(delta, 'W2'),
        'W3': normalized_penalty_share(delta, 'W3'),
        'weightedW2': normalized_penalty_share(delta, 'weightedW2'),
        'adaptive': normalized_penalty_share(delta, 'adaptive'),
    }
    make_quantile_plot(u, q_b, q, QUANTILE_CONFIG)
    make_combined_penalty_plot(u, shares, PENALTY_CONFIG)


if __name__ == '__main__':
    main()
