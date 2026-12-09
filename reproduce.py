"""Reproduce the numerical results and figures of the paper."""
from pathlib import Path
import argparse
import hashlib
import warnings
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CODE = ROOT / 'code'
RESULTS = ROOT / 'results'
DATA = ROOT / 'data'


def run_script(group, script, destination, *args, **settings):
    destination.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               REPLICATION_OUTPUT_DIR=str(destination), MPLBACKEND='Agg')
    env.update({k: str(v) for k, v in settings.items()})
    print(f'Running {script}', flush=True)
    subprocess.run([sys.executable, str(CODE / group / script), *map(str, args)],
                   cwd=ROOT, env=env, check=True)


def analytical(out):
    for name in ('verify_part4.py', 'verify_part5.py', 'verify_part6.py'):
        run_script('analytical', name, out / 'analytical')
    from code_support import analytical_tables
    analytical_tables(out / 'analytical')


def one_factor(out):
    for name in ('part7_experiment.py', 'audit_stress_constraints.py',
                 'figure_postshift.py', 'check_parameter_sweep.py', 'part7_grid_check.py'):
        run_script('one_factor', name, out / 'one_factor')


def sir_cev(out):
    dest = out / 'sir_cev'
    run_script('sir_cev', 'pj_replication.py', dest, '--n', 50000, '--steps', 300, '--seed', 20261109)
    for name in ('pj_distance_extension.py', 'pj_stress_calibrations.py'):
        run_script('sir_cev', name, dest)
    from code_support import sir_cev_moments
    sir_cev_moments(dest)


def robustness(out):
    """Additional SIR–CEV seed and grid diagnostics (not required for plotted baseline results)."""
    import pandas as pd
    dest = out / 'sir_cev'
    base = pd.read_csv(dest / 'pj_extension_results.csv')
    def primary(frame):
        return frame[(frame.risk == 'TVaR10') & (frame.epsilon > .05)]
    seeds, grids = [], []
    for seed in (20261109, 20261110, 20261111):
        if seed == 20261109:
            frame = base
        else:
            target = dest / f'seed_{seed}'
            run_script('sir_cev', 'pj_replication.py', target, '--n', 40000, '--steps', 300, '--seed', seed)
            run_script('sir_cev', 'pj_distance_extension.py', target, REPLICATION_SEED=seed)
            frame = pd.read_csv(target / 'pj_extension_results.csv')
        for _, r in primary(frame).iterrows():
            seeds.append(dict(run='main_50k' if seed == 20261109 else f'seed_{seed}', metric=r.metric,
                              low_wealth=r.opt_worst_decile, tracking_rmse=r.tracking_rmse,
                              feasibility_error=r.primal_residual))
    for n in (40, 60, 80):
        if n == 60:
            frame = base
        else:
            target = dest / f'grid_{n}'
            target.mkdir(exist_ok=True)
            shutil.copy2(dest / 'pj_sircev_paths.npz', target / 'pj_sircev_paths.npz')
            run_script('sir_cev', 'pj_distance_extension.py', target, REPLICATION_GRID=n)
            frame = pd.read_csv(target / 'pj_extension_results.csv')
        for _, r in primary(frame).iterrows():
            grids.append(dict(grid_size=n, metric=r.metric, low_wealth=r.opt_worst_decile,
                              tracking_rmse=r.tracking_rmse, primal_residual=r.primal_residual,
                              solver_success=r.solver_success))
    pd.DataFrame(seeds).to_csv(dest / 'pj_crossseed_comparisons.csv', index=False)
    pd.DataFrame(grids).to_csv(dest / 'pj_grid_refinement.csv', index=False)


def check_historical_data(allow_revised=False):
    for line in (DATA / 'checksums.sha256').read_text().splitlines():
        expected, name = line.split()
        path = DATA / name
        if not path.is_file():
            raise SystemExit(f'Missing {path.name}. See data/README.md for download instructions.')
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            message = f'{name}: checksum differs from the September 2026 snapshot.'
            if not allow_revised:
                raise SystemExit(message + ' Supply the original file or use --allow-revised-data.')
            warnings.warn(message + ' Results may differ from the manuscript.', stacklevel=2)


def historical(out):
    for n in (120, 60):
        dest = out / 'historical' / f'{n}m'
        run_script('historical', 'french_monthly_rolling.py', dest,
                   '--factors', DATA / 'F-F_Research_Data_Factors_CSV.zip',
                   '--industries', DATA / '10_Industry_Portfolios_CSV.zip',
                   '--styles', DATA / '6_Portfolios_2x3_CSV.zip',
                   '--out', dest, '--train-months', n, '--start', '2000-01')
    run_script('historical', 'historical_diagnostics.py', out / 'historical' / '120m')


def figures(source, out):
    from code_support import figure_inputs
    target = out / 'figures'
    figure_inputs(source, target / 'data')
    for script in sorted((CODE / 'figures').glob('Fig_*.py')):
        if script.name == 'Fig_4_HistoricalCumulativeWealth.py' and not (target / 'data' / 'Fig_4_HistoricalCumulativeWealth_source.csv').exists():
            if source != RESULTS:
                raise FileNotFoundError('Run the historical recomputation before generating Figure 4.')
            (target / 'plots').mkdir(parents=True, exist_ok=True)
            for pdf in (RESULTS / 'figures').glob('Fig_4[AB]_*.pdf'):
                shutil.copy2(pdf, target / 'plots' / pdf.name)
            print('Figure 4: archived PDFs copied; recompute with local source data to regenerate.')
            continue
        run_script('figures', script.name, target, REPLICATION_FIGURE_DIR=target)
    expected = {p.name for p in (RESULTS / 'figures').glob('*.pdf')}
    actual = {p.name for p in (target / 'plots').glob('*.pdf')}
    if expected != actual:
        raise RuntimeError(f'Figure outputs differ from manuscript: missing={expected-actual}, extra={actual-expected}')
    print(f'{len(actual)} figure panels available.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('saved', 'recompute'), default='saved',
                   help='Use archived numerical results or recompute from data and model parameters.')
    p.add_argument('--task', choices=('all', 'analytical', 'one-factor', 'sir-cev', 'robustness', 'historical', 'figures', 'tables'), default='all')
    p.add_argument('--allow-revised-data', action='store_true', help='Permit different French Data Library vintages; results may change.')
    a = p.parse_args()
    if a.mode == 'recompute' and a.task in ('all', 'historical'):
        check_historical_data(a.allow_revised_data)
    out = ROOT / 'output' / ('recomputed' if a.mode == 'recompute' else 'saved')
    out.mkdir(parents=True, exist_ok=True)
    if a.mode == 'recompute':
        tasks = {'analytical': analytical, 'one-factor': one_factor, 'sir-cev': sir_cev,
                 'robustness': robustness, 'historical': historical}
        if a.task == 'all':
            for fn in tasks.values():
                fn(out)
        elif a.task in tasks:
            tasks[a.task](out)
            return
        source = out
    else:
        if a.task not in ('all', 'figures', 'tables'):
            p.error('Use --mode recompute for numerical experiments.')
        source = RESULTS
    if a.task in ('all', 'tables'):
        from code_support import tables
        tables(source, out / 'tables')
    if a.task in ('all', 'figures'):
        figures(source, out)
    print(f'Outputs: {out}')


if __name__ == '__main__':
    main()
