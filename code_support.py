"""Tables and figure inputs using the outputs of the numerical experiments."""
from pathlib import Path
import importlib.util
import json
import shutil
import numpy as np
import pandas as pd
from scipy.integrate import quad

ROOT = Path(__file__).resolve().parent
DISTANCES = ['W2', 'W3', 'weightedW2', 'adaptive']
DISPLAY = {'W2':'W2', 'W3':'W3', 'weightedW2':'Weighted W2', 'adaptive':'Adaptive'}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def analytical_tables(destination):
    destination.mkdir(parents=True, exist_ok=True)
    mod = load_module('displacements', ROOT/'code/figures/Fig_C_3_OptimalWealthDisplacements.py')
    rows = []
    _, radii = mod.exact_displacements(np.array([0.5]))
    for metric, radius in radii.items():
        def d(u): return float(mod.exact_displacements(np.array([u]))[0][metric][0])
        gain = quad(lambda u: 2*u*d(u), 0, 1, points=[.25,.75])[0]
        cost = quad(lambda u: (9/8-u/4)*(u+d(u)), 0, 1, points=[.25,.75])[0]
        rows.append(dict(distance=metric,radius=radius,risk=-2/3-gain,risk_improvement=gain,budget_slack=7/12-cost))
    pd.DataFrame(rows).to_csv(destination/'Table_C_1.csv',index=False)
    mod = load_module('convergence', ROOT/'code/figures/Fig_C_4_AdaptiveValueConvergence.py')
    mod.calculate_results()[0].to_csv(destination/'Table_C_2.csv',index=False)


def sir_cev_moments(dest):
    r = pd.read_csv(dest/'pj_extension_results.csv')
    with np.load(dest/'pj_extension_quantiles.npz') as q, np.load(dest/'pj_sircev_paths.npz') as z:
        masses = q['masses']; mean0 = masses @ q['qB']; x = z['wealth']; rows=[]
        for _, row in r.iterrows():
            v=q[f'{row.risk}_{row.metric}_{row.epsilon:.5f}']; mean=masses@v
            rows.append(dict(risk=row.risk,metric=row.metric,epsilon=row.epsilon,mean_return=mean-1,
                             std_return=np.sqrt(masses@((v-mean)**2)),
                             gain_loss_ratio=(masses@np.maximum(v-mean0,0))/(masses@np.maximum(mean0-v,0)),
                             lower_tail_gain_vs_benchmark=row.opt_worst_decile-np.sort(x)[:len(x)//10].mean()))
        pd.DataFrame(rows).to_csv(dest/'pj_extension_moments.csv',index=False)
        pd.DataFrame({'quantity':['Benchmark mean return (%)','Benchmark std. dev. (%)','Benchmark lower 10% mean wealth','Benchmark upper 10% mean wealth'],
                      'published':[28.9,48.2,.58,2.25],
                      'replicated':[(x.mean()-1)*100,x.std(ddof=1)*100,np.sort(x)[:len(x)//10].mean(),np.sort(x)[-len(x)//10:].mean()]}).to_csv(dest/'pj_benchmark_published_comparison.csv',index=False)


def tables(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    def read(group,name): return pd.read_csv(source/group/name)
    def save(frame,name): frame.to_csv(destination/f'{name}.csv',index=False)
    one=read('one_factor','part7_market_results.csv'); base=one[one.regime=='Baseline']
    save(base[['calibration','distance','tail_gain','tracking_rmse','tracking_shortfall_es95']], 'Table_1')
    sir=read('sir_cev','pj_extension_results.csv'); main=sir[np.isclose(sir.epsilon,.1)]
    save(main[['risk','metric','opt_worst_decile','opt_risk','common_W2','tracking_rmse']], 'Table_2')
    h=source/'historical/120m'; hist=pd.read_csv(h/'historical_summary.csv')
    for cal,name in [('broad','Table_3'),('lower-tail','Table_D_7')]:
        d=hist[hist.calibration==cal][['universe','distance','lower_tail_gain','tracking_RMSE_month','net_CAGR_10bps','mean_quarterly_one_way_turnover']].copy()
        cols=d.columns[2:];d[cols]*=100;d.columns=['universe','distance','tail_gain_pp','tracking_rmse_pp','net_CAGR_percent','turnover_percent'];save(d,name)
    d=pd.read_csv(h/'paired_block_bootstrap.csv');d=d[(d.calibration=='broad')&(d.criterion=='tracking')&d.comparison.isin(['W3 minus W2','Adaptive minus W2'])].copy()
    d[['difference','ci_low','ci_high']]*=100;save(d,'Table_4')
    analytical_tables(destination)
    meta=json.loads((source/'one_factor/part7_diagnostics.json').read_text()); save(pd.DataFrame([{k:meta[k] for k in ['T','rf','mu','sigma','equity_weight','tail_probability','n_grid','n_holdout_scenarios','simulation_seed']}]),'Table_D_1')
    save(one[one.calibration=='down'][['drift','distance','tail_gain']],'Table_D_2')
    d=read('one_factor','audit_postshift_distance.csv');save(d[np.isclose(d.physical_drift,.015)][['calibration','distance','ratio']],'Table_D_3')
    d=read('one_factor','market_sensitivity.csv'); s=read('one_factor','calibration_sensitivity.csv')
    rows=[]
    for market,g in d.groupby('market',sort=False):
        best=s[s.market==market]; col=[c for c in best.columns if 'response' in c or 'perturbation' in c or 'L2' in c or 'l2' in c][0]
        rows.append(dict(market=market,sigma=g.sigma.iloc[0],equity=g.equity.iloc[0],largest_tail_gain=g.groupby('distance').lower_tail_gain.mean().idxmax(),lowest_tracking_rmse=g.groupby('distance').tracking_rmse.mean().idxmin(),lowest_calibration_response=best.loc[best[col].idxmin(),'distance']))
    save(pd.DataFrame(rows),'Table_D_4')
    save(read('sir_cev','pj_benchmark_published_comparison.csv'),'Table_D_5')
    mom=read('sir_cev','pj_extension_moments.csv'); x=sir[sir.metric=='W2'].merge(mom[mom.metric=='W2'],on=['risk','metric','epsilon']);
    x=x[['risk','epsilon','opt_risk','mean_return','std_return']].copy(); x['epsilon_squared']=x.epsilon**2
    x['published_risk']=[-.83,-.67,-1.23]; x['published_mean_return']=[.277,.311,.349]; x['published_std_return']=[.437,.471,.517]
    save(x,'Table_D_6')
    x=pd.read_csv(h/'cross_calibration_stability.csv');x['return_response_rmse_pp']=100*x.realized_return_response_RMSE; save(x[['universe','distance','mean_quarter_weight_L2','return_response_rmse_pp']],'Table_D_8')


def figure_inputs(source, dest):
    dest.mkdir(parents=True,exist_ok=True)
    one=source/'one_factor'; sir=source/'sir_cev'; hist=source/'historical/120m'; hist60=source/'historical/60m'
    def csv(frame,name): frame.to_csv(dest/name,index=False)
    if (one/'part7_solutions.npz').exists():
        shutil.copy2(one/'part7_solutions.npz',dest/'part7_solutions.npz')
    else:
        if source != ROOT/'results': raise FileNotFoundError(one/'part7_solutions.npz')
        for p in (source/'figure_inputs').glob('*.csv'): shutil.copy2(p,dest/p.name)
        (dest/'part7_solutions.npz').unlink(missing_ok=True)
    for name in ('pj_sircev_paths.npz','pj_extension_quantiles.npz'): shutil.copy2(sir/name,dest/name)
    # CoIn rank construction, identical to the simulation's quantile optimizer.
    with np.load(sir/'pj_sircev_paths.npz') as paths, np.load(sir/'pj_extension_quantiles.npz') as q:
        x=paths['wealth']; z=paths['sdf']; m=len(x); n=len(q['u']); order=np.argsort(x,kind='stable'); ub=np.empty(m);ub[order]=(np.arange(m)+.5)/m;v=ub.copy()
        for j in range(10):
            ids=np.flatnonzero((ub>=j/40)&(ub<(j+1)/40)); ranks=np.empty(len(ids)); ranks[np.argsort(z[ids],kind='stable')]=(np.arange(len(ids))+.5)/len(ids);v[ids]=.25*(1-ranks)
        bins=np.array_split(np.argsort(v,kind='stable'),n); values={}; quantiles={'u':q['u'],'benchmark':q['qB']}
        for k in DISTANCES:
            vec=q[f'TVaR10_{k}_0.10000']; quantiles[k]=vec; state=np.empty(m)
            for i,ids in enumerate(bins):state[ids]=vec[i]
            values['optimal_'+('weighted_W2' if k=='weightedW2' else k)]=state
        np.savez_compressed(dest/'Fig_D_4_StatewiseBenchmarkTracking_source.npz',benchmark_wealth=x,**values)
        csv(pd.DataFrame(quantiles),'Fig_3_OptimalTerminalWealthQuantiles_source.csv')
        lower=np.sort(x)[:len(x)//10].mean()
    a=pd.read_csv(one/'part7_market_results.csv');a=a[a.regime=='Baseline'].copy(); a['scenario']=a.calibration.map({'down':'L','broad':'B'}); a['distance_display']=a.distance.map(DISPLAY)
    csv(a[['scenario','calibration','distance','distance_display','tracking_rmse','tail_gain']],'Fig_D_1_Tradeoff_source.csv')
    shutil.copy2(one/'audit_postshift_distance.csv',dest/'Fig_D_2_PostDecisionDistanceRatios_source.csv')
    a=a[a.calibration=='down'].merge(pd.read_csv(one/'part7_calibration_stability.csv'),on='distance'); a=a.rename(columns={'tail_gain':'lower_tail_gain','calibration_perturbation_L2':'calibration_response_l2'});a['market']='One-factor market'
    b=pd.read_csv(sir/'pj_extension_results.csv');b=b[(b.risk=='TVaR10')&np.isclose(b.epsilon,.1)].merge(pd.read_csv(sir/'pj_stress_stability.csv'),on='metric');b['lower_tail_gain']=b.opt_worst_decile-lower;b['market']='Five-year SIR-CEV';b=b.rename(columns={'metric':'distance'})
    cols=['market','distance','lower_tail_gain','tracking_rmse','calibration_response_l2']; c=pd.concat([a[cols],b[cols]]); c['distance']=c.distance.map(DISPLAY);csv(c,'Fig_D_7_TwoMarketCriteria_source.csv')
    shutil.copy2(hist/'historical_summary.csv',dest/'Distance_Geometry_Historical_Summary.csv')
    monthly = hist/'monthly_out_of_sample.csv'
    if monthly.exists():
        shutil.copy2(monthly,dest/'Fig_4_HistoricalCumulativeWealth_source.csv')
    else:
        (dest/'Fig_4_HistoricalCumulativeWealth_source.csv').unlink(missing_ok=True)
    keys=['universe','distance']; a=pd.read_csv(hist60/'historical_summary.csv');b=pd.read_csv(hist/'historical_summary.csv');a=a[a.calibration=='broad'];b=b[b.calibration=='broad'];d=a[keys+['tracking_RMSE_month']].merge(b[keys+['tracking_RMSE_month']],on=keys,suffixes=('_60','_120'));d['tracking_60_pp']=100*d.tracking_RMSE_month_60;d['tracking_120_pp']=100*d.tracking_RMSE_month_120;d['improvement_pp']=d.tracking_60_pp-d.tracking_120_pp;csv(d[keys+['tracking_60_pp','tracking_120_pp','improvement_pp']],'Fig_D_9_HistoricalWindowRobustness_source.csv')
