from __future__ import annotations
"""Fig D 6 WealthDistributions."""

from pathlib import Path
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator
from scipy.stats import gaussian_kde

ROOT_DIR = Path(os.environ.get('REPLICATION_FIGURE_DIR', Path(__file__).resolve().parent))
DATA_DIR = ROOT_DIR / 'data'
PLOTS_DIR = ROOT_DIR / 'plots'
SOURCE_Q = DATA_DIR / 'pj_extension_quantiles.npz'
SOURCE_PATHS = DATA_DIR / 'pj_sircev_paths.npz'

FIG_SIZE = (2.5, 2.5)
X_LIMITS = (0.30, 3.00)
Y_LIMITS = (0.0, 7.8)
X_MAJOR_TICKS = np.arange(0.5, 3.01, 0.5)
Y_MAJOR_TICKS = np.arange(0.0, 8.0, 1.0)
X_LABEL = r'Terminal wealth $x$'
Y_LABEL = 'Density'
LEGEND_LOC = 'upper right'
LEGEND_FRAMEON = True
BENCHMARK_LABEL = 'Benchmark density'
OPTIMAL_LABEL = 'Optimal payoff'
BENCHMARK_COLOR = '#000000'
BENCHMARK_LINEWIDTH = 1.25
HIST_ALPHA = 0.57
BINS = np.linspace(X_LIMITS[0], X_LIMITS[1], 95)

PANEL_CONFIGS = {
    'W2': {
        'stem': 'Fig_D_6A_WealthDistributions',
        'title': r'$W_2$',
        'color': '#FF00FF',
    },
    'W3': {
        'stem': 'Fig_D_6B_WealthDistributions',
        'title': r'$W_3$',
        'color': '#00FFFF',
    },
    'weightedW2': {
        'stem': 'Fig_D_6C_WealthDistributions',
        'title': r'Weighted $W_2$',
        'color': '#FFA500',
    },
    'adaptive': {
        'stem': 'Fig_D_6D_WealthDistributions',
        'title': r'Adaptive $D_{\mathcal{W}}$',
        'color': '#0000FF',
    },
}
PLOT_ORDER = ['W2', 'W3', 'weightedW2', 'adaptive']


def apply_science_style() -> None:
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
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'legend.fontsize': 8,
        'axes.linewidth': 0.8,
        'axes.edgecolor': 'black',
        'axes.labelcolor': 'black',
        'xtick.color': 'black',
        'ytick.color': 'black',
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'xtick.major.size': 3.0,
        'ytick.major.size': 3.0,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
        'axes.grid': False,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
    })


def load_arrays():
    if not SOURCE_Q.exists() or not SOURCE_PATHS.exists():
        raise FileNotFoundError('Missing B.8 source data files in data/.')
    return np.load(SOURCE_Q), np.load(SOURCE_PATHS)


def solution(q, name: str) -> np.ndarray:
    return q[f'TVaR10_{name}_0.10000']


def reconstruct_state_arrays(q, path_data):
    X = path_data['wealth']
    z = path_data['sdf']
    m = len(X)
    n = len(q['u'])

    ordB = np.argsort(X, kind='stable')
    U = np.empty(m)
    U[ordB] = (np.arange(m) + 0.5) / m
    v = U.copy()
    ucdf = np.full(m, np.nan)
    for j in range(40):
        ids = np.where((U >= j / 40) & (U < (j + 1) / 40))[0]
        if not len(ids):
            continue
        order = np.argsort(z[ids], kind='stable')
        r = np.empty(len(ids))
        r[order] = (np.arange(len(ids)) + 0.5) / len(ids)
        ucdf[ids] = r
        if (j + 0.5) / 40 <= 0.25:
            v[ids] = 0.25 * (1 - r)
    if not np.isfinite(ucdf).all():
        raise ValueError('Failed to reconstruct CoIn ranks.')

    ordV = np.argsort(v, kind='stable')
    idxsplits = np.array_split(ordV, n)
    state = {}
    for nm in PLOT_ORDER:
        vals = solution(q, nm)
        ys = np.empty(m)
        for j, ids in enumerate(idxsplits):
            ys[ids] = vals[j]
        state[nm] = ys
    return X, state


def save_plot(fig, stem: str) -> None:
    for ext in ('pdf',):
        out = PLOTS_DIR / f'{stem}.{ext}'
        if ext == 'jpg':
            fig.savefig(out, format='jpg', dpi=450, bbox_inches='tight', pad_inches=0.08,
                        pil_kwargs={'quality': 95, 'subsampling': 0})
        else:
            fig.savefig(out, format=ext, bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)


def make_panel(name: str, optimal_values: np.ndarray, benchmark_density_x: np.ndarray,
               benchmark_density_y: np.ndarray) -> None:
    cfg = PANEL_CONFIGS[name]
    fig, ax = plt.subplots(figsize=FIG_SIZE)

    ax.hist(optimal_values, bins=BINS, density=True,
            color=cfg['color'], alpha=HIST_ALPHA,
            edgecolor='none', label=OPTIMAL_LABEL, zorder=2)
    ax.plot(benchmark_density_x, benchmark_density_y,
            color=BENCHMARK_COLOR, lw=BENCHMARK_LINEWIDTH,
            label=BENCHMARK_LABEL, zorder=3)

    ax.set_title(cfg['title'], loc='left')
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(Y_LABEL)
    ax.set_xlim(*X_LIMITS)
    ax.set_ylim(*Y_LIMITS)
    ax.xaxis.set_major_locator(FixedLocator(X_MAJOR_TICKS))
    ax.yaxis.set_major_locator(FixedLocator(Y_MAJOR_TICKS))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.0f'))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.minorticks_off()
    ax.tick_params(axis='both', which='major', top=True, right=True, direction='in')
    ax.grid(False)
    ax.set_axisbelow(True)
    ax.legend(loc=LEGEND_LOC, frameon=LEGEND_FRAMEON,
              borderaxespad=0.3, labelspacing=0.35)

    fig.tight_layout(pad=0.8)
    save_plot(fig, cfg['stem'])


def save_plot_data(xx: np.ndarray, benchmark_density: np.ndarray, state: dict[str, np.ndarray]) -> None:
    pd.DataFrame({
        'benchmark_density_x': xx,
        'benchmark_density_y': benchmark_density,
    }).to_csv(DATA_DIR / 'Fig_B_8_benchmark_density.csv', index=False, float_format='%.12g')
    rows = []
    for name in PLOT_ORDER:
        for val in state[name]:
            rows.append({'distance': name, 'optimal_terminal_wealth': float(val)})
    pd.DataFrame(rows).to_csv(DATA_DIR / 'Fig_B_8_optimal_terminal_wealth_samples.csv', index=False, float_format='%.12g')


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    apply_science_style()
    q, path_data = load_arrays()
    X, state = reconstruct_state_arrays(q, path_data)
    xx = np.linspace(X_LIMITS[0], X_LIMITS[1], 340)
    benchmark_density = gaussian_kde(X, bw_method='scott')(xx)

    for name in PLOT_ORDER:
        make_panel(name, state[name], xx, benchmark_density)

    save_plot_data(xx, benchmark_density, state)
    parameters = {
        'source_quantiles': str(SOURCE_Q.name),
        'source_paths': str(SOURCE_PATHS.name),
        'panel_colors': {k: v['color'] for k, v in PANEL_CONFIGS.items()},
        'benchmark_color': BENCHMARK_COLOR,
        'x_limits': X_LIMITS,
        'y_limits': Y_LIMITS,
    }
    (DATA_DIR / 'Fig_B_8_parameters.json').write_text(json.dumps(parameters, indent=2), encoding='utf-8')
    print('Saved Figure D.6A--D.')


if __name__ == '__main__':
    main()
