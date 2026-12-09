"""Paired uncertainty, calibration response and crisis-event checks for French monthly historical evaluation."""
from pathlib import Path
import numpy as np, pandas as pd
from french_monthly_rolling import risk_bottom
import os
OUT=Path(os.environ.get('REPLICATION_OUTPUT_DIR', Path(__file__).resolve().parent))
R=pd.read_csv(OUT/'monthly_out_of_sample.csv');W=pd.read_csv(OUT/'quarterly_weights.csv')
S=pd.read_csv(OUT/'historical_summary.csv')

def boot_indices(n,B=2500,bl=12,seed=20261109):
    rng=np.random.default_rng(seed);starts=rng.integers(0,n,(B,(n+bl-1)//bl))
    return ((starts[:,:,None]+np.arange(bl)[None,None,:])%n).reshape(B,-1)[:,:n]

def bottom_array(a,alpha=.1):
    y=np.sort(a,axis=1);x=alpha*a.shape[1];n=int(x);f=x-n
    return (np.sum(y[:,:n],axis=1)+f*y[:,n])/x

rows=[]
for (u,c),g in R.groupby(['universe','calibration']):
    p=g.pivot(index='month',columns='distance',values='portfolio_return').sort_index()
    bm=g[['month','benchmark_return']].drop_duplicates().set_index('month').reindex(p.index).benchmark_return.to_numpy()
    arr={k:p[k].to_numpy() for k in p.columns}
    idx=boot_indices(len(bm))
    for a,b,metric in [('W3','W2','tracking'),('Adaptive','W2','tracking'),('Weighted W2','W2','lower_tail'),('Adaptive','W3','tracking'),('W3','W2','lower_tail'),('Adaptive','W2','lower_tail')]:
        aa,bb=arr[a],arr[b]
        if metric=='tracking':
            v=np.sqrt(np.mean((aa-bm)**2))-np.sqrt(np.mean((bb-bm)**2))
            boot=np.sqrt(np.mean((aa[idx]-bm[idx])**2,axis=1))-np.sqrt(np.mean((bb[idx]-bm[idx])**2,axis=1))
        else:
            v=risk_bottom(aa,np.empty((len(aa),0)))[0]-risk_bottom(bb,np.empty((len(bb),0)))[0]
            boot=bottom_array(aa[idx])-bottom_array(bb[idx])
        lo,hi=np.quantile(boot,[.025,.975]);rows.append(dict(universe=u,calibration=c,comparison=f'{a} minus {b}',criterion=metric,difference=v,ci_low=lo,ci_high=hi,boot_n=len(boot),block_months=12))
pd.DataFrame(rows).to_csv(OUT/'paired_block_bootstrap.csv',index=False)

stab=[]
for (u,k),g in W.groupby(['universe','distance']):
    asset=[c for c in g.columns if c not in ['universe','quarter','calibration','distance','turnover_at_rebalance'] and g[c].notna().all()]
    q=g.pivot(index='quarter',columns='calibration',values=asset)
    if not all((a,'broad') in q.columns and (a,'lower-tail') in q.columns for a in asset):raise ValueError('missing paired calibration weights')
    x=q.loc[:,[(a,'broad') for a in asset]].to_numpy()
    y=q.loc[:,[(a,'lower-tail') for a in asset]].to_numpy()
    diff=x-y
    rr=R[(R.universe==u)&(R.distance==k)].pivot(index='month',columns='calibration',values='portfolio_return')
    stab.append(dict(universe=u,distance=k,quarters=len(x),mean_quarter_weight_L2=np.mean(np.linalg.norm(diff,axis=1)),median_weight_L2=np.median(np.linalg.norm(diff,axis=1)),mean_oneway_weight_change=np.mean(.5*np.sum(np.abs(diff),axis=1)),realized_return_response_RMSE=np.sqrt(np.mean((rr['broad']-rr['lower-tail'])**2))))
pd.DataFrame(stab).to_csv(OUT/'cross_calibration_stability.csv',index=False)

# Subperiod risk breakdown, historical active wealth, and normalized benchmark price path
periods=[('2000-2009','2000-01','2009-12'),('2010-2019','2010-01','2019-12'),('2020-2026','2020-01','2026-09'),('GFC 2008-2009','2008-01','2009-12'),('COVID 2020','2020-01','2020-12'),('2022','2022-01','2022-12')]
sub=[]
for (u,c,k),g in R.groupby(['universe','calibration','distance']):
    for label,a,b in periods:
        r=g[(g.month>=a)&(g.month<=b)].sort_values('month')
        if len(r)==0:continue
        port=r.portfolio_return.to_numpy();bm=r.benchmark_return.to_numpy()
        sub.append(dict(universe=u,calibration=c,distance=k,period=label,n_months=len(r),cumulative_portfolio=np.prod(1+port)-1,cumulative_market=np.prod(1+bm)-1,mean_active_return=np.mean(port-bm),tracking_RMSE=np.sqrt(np.mean((port-bm)**2)),worst_10pct_gain=risk_bottom(port,np.empty((len(port),0)))[0]-risk_bottom(bm,np.empty((len(bm),0)))[0]))
pd.DataFrame(sub).to_csv(OUT/'subperiod_results.csv',index=False)
print('=== STABILITY ===')
print(pd.DataFrame(stab).round(5).to_string(index=False))
print('\n=== BOOTSTRAP broad ===')
print(pd.DataFrame(rows).query("calibration=='broad'")[['universe','comparison','criterion','difference','ci_low','ci_high']].round(5).to_string(index=False))
