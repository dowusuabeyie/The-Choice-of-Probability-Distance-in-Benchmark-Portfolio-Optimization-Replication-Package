from __future__ import annotations
"""Fig D 1 StressCalibrationTradeoff."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT_DIR = Path(os.environ.get('REPLICATION_FIGURE_DIR', Path(__file__).resolve().parent))
DATA_DIR = ROOT_DIR / 'data'
PLOTS_DIR = ROOT_DIR / 'plots'
SOURCE_CSV = DATA_DIR / 'Fig_D_1_Tradeoff_source.csv'

FIGSIZE = (3.5, 2.5)
SCENARIO_STYLE = {
    'L': dict(color='#000000', marker='o', label='Lower-tail stress calibration'),
    'B': dict(color='#FFA500', marker='^', label='Broad stress calibration'),
}
DISTANCE_ORDER = ['W2','W3','weightedW2','adaptive']
DISPLAY_NAMES = {'W2': r'$W_2$', 'W3': r'$W_3$', 'weightedW2': r'Weighted $W_2$', 'adaptive': r'Adaptive $D_{\mathcal{W}}$'}
LABEL_POSITIONS = {
    ('L', 'W2'):         dict(dx=-5, dy=3, ha='right', va='bottom'),
    ('L', 'W3'):         dict(dx=1,   dy=4,  ha='left',  va='bottom'),
    ('L', 'weightedW2'): dict(dx=-2,   dy=5,  ha='left',  va='bottom'),
    ('L', 'adaptive'):   dict(dx=7,  dy=-1,ha='left',  va='top'),
    ('B', 'W2'):         dict(dx=8,   dy=0,  ha='left',  va='center'),
    ('B', 'W3'):         dict(dx=6,   dy=-3, ha='left',  va='center'),
    ('B', 'weightedW2'): dict(dx=-4,  dy=-7, ha='right', va='top'),
    ('B', 'adaptive'):   dict(dx=9,  dy=-1,ha='left',  va='top'),
}
LABEL_FONT_SIZE = 7.4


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
        'legend.fontsize': 7.8,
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
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
        'axes.grid': False,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
    })

def load_values() -> pd.DataFrame:
    cols=['scenario','distance','distance_display','tracking_rmse','tail_gain']
    df=pd.read_csv(SOURCE_CSV)
    return df

def make_plot(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for scenario in ['L','B']:
        sub = df[df['scenario']==scenario].copy()
        style = SCENARIO_STYLE[scenario]
        ax.scatter(sub['tracking_rmse'], sub['tail_gain'], s=46, marker=style['marker'],
                   color=style['color'], edgecolors=style['color'], linewidths=0.6, zorder=3)
        for _, row in sub.iterrows():
            key = (scenario, row['distance'])
            p = LABEL_POSITIONS[key]
            ax.annotate(
                DISPLAY_NAMES[row['distance']],
                (row['tracking_rmse'], row['tail_gain']),
                xytext=(p['dx'], p['dy']),
                textcoords='offset points',
                ha=p['ha'], va=p['va'],
                fontsize=LABEL_FONT_SIZE, zorder=5,
            )
    ax.set_xlabel('RMSE (benchmark tracking)')
    ax.set_ylabel('Gain in worst-decile mean wealth')
    ax.set_xlim(0.0215, 0.0385)
    ax.set_ylim(0.055, 0.0915)
    ax.tick_params(axis='both', which='major', top=True, right=True, direction='in')
    ax.grid(False)
    handles=[
        Line2D([], [], linestyle='None', marker=SCENARIO_STYLE[s]['marker'], color=SCENARIO_STYLE[s]['color'],
               markerfacecolor=SCENARIO_STYLE[s]['color'], markeredgecolor=SCENARIO_STYLE[s]['color'],
               markersize=5.0, label=SCENARIO_STYLE[s]['label'])
        for s in ['L','B']
    ]
    ax.legend(handles=handles, loc='upper left', frameon=True, handlelength=1.0, borderaxespad=0.3, labelspacing=0.3)
    fig.tight_layout(pad=0.8)
    stem='Fig_D_1_StressCalibrationTradeoff'
    for ext in ('pdf',):
        out=PLOTS_DIR/f'{stem}.{ext}'
        if ext=='jpg':
            fig.savefig(out, format='jpg', dpi=450, bbox_inches='tight', pad_inches=0.08,
                        pil_kwargs={'quality':95,'subsampling':0})
        else:
            fig.savefig(out, format=ext, bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)

def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    apply_science_style()
    df = load_values()
    df.to_csv(DATA_DIR/'Fig_D_1_StressCalibrationTradeoff_plotted_values.csv', index=False, float_format='%.12g')
    make_plot(df)
    print('Saved Figure D.1.')

if __name__=='__main__':
    main()
