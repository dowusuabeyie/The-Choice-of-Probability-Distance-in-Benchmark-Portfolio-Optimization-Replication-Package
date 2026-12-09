import os
"""Supplementary model-parameter sensitivity, 30-quantile grid, synthetic finance only.
Independent market and tolerance recomputation. No claim of historical accuracy.
"""
import importlib.util, numpy as np, pandas as pd
from scipy.stats import norm
from pathlib import Path
root=Path(os.environ.get('REPLICATION_OUTPUT_DIR', Path(__file__).resolve().parent))
spec=importlib.util.spec_from_file_location('exp',Path(__file__).with_name('part7_experiment.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.N=30
m.u=(np.arange(m.N)+.5)/m.N; m.du=1/m.N;m.z=norm.ppf(m.u)
m.gamma=(m.u<=m.alpha).astype(float)/m.alpha
m.wt=(1+m.u)/1.5
markets=[('benchmark',.075,.20,.60),('low_vol',.075,.16,.60),('high_vol',.075,.24,.60),('low_equity',.075,.20,.40),('high_equity',.075,.20,.80)]
rows=[]; stabilities=[]
for label,mu,sigma,delta in markets:
 m.mu=mu;m.sig=sigma;m.delta=delta
 m.theta=(m.mu-m.rf)/m.sig
 m.mb=np.log(m.x0)+(m.rf+m.delta*(m.mu-m.rf)-.5*(m.delta*m.sig)**2)*m.T
 m.b=m.delta*m.sig*np.sqrt(m.T)
 m.qB=np.exp(m.mb+m.b*m.z)
 m.xi=np.exp(-m.rf*m.T-.5*m.theta**2*m.T-m.theta*np.sqrt(m.T)*m.z)
 m.budget=float(np.mean(m.xi*m.qB))
 m.stress_down=m.qB*(1-.05*(1-m.u))
 m.stress_broad=m.qB*(1-.03)
 m.calib={'down':m.stress_down-m.qB,'broad':m.stress_broad-m.qB}
 sols={}
 for cal in ('down','broad'):
  for dist in m.names:
   r=m.solve(dist,cal)
   if r['primal_error']>1e-7 or 'successfully' not in r['solver']:
    raise ValueError(f'Uncertified solve: {label} {cal} {dist} {r}')
   sols[(cal,dist)]=r
   diff=r['q']-m.qB
   gain=float(np.mean(r['q'][m.u<=.1])-np.mean(m.qB[m.u<=.1]))
   rows.append(dict(market=label,mu=mu,sigma=sigma,equity=delta,calibration=cal,distance=dist,
    lower_tail_gain=gain,tracking_rmse=float(np.sqrt(np.mean(diff**2))),
    shortfall_es95=float(np.mean(np.sort(np.maximum(-diff,0))[-max(1,int(round(m.N*.05))):])),
    max_budget_violation=float(max(0,-r['budget_slack'])),
    max_constraint_violation=float(r['primal_error'])))
 for dist in m.names:
  stabilities.append(dict(market=label,mu=mu,sigma=sigma,equity=delta,distance=dist,
    calibration_response=float(np.sqrt(np.mean((sols[('down',dist)]['q']-sols[('broad',dist)]['q'])**2)))))
 print(label,'passed',len(rows),'runs',flush=True)
rr=pd.DataFrame(rows);ss=pd.DataFrame(stabilities)
rr.to_csv(root/'market_sensitivity.csv',index=False)
ss.to_csv(root/'calibration_sensitivity.csv',index=False)
print('Winners of tail gain / tracking RMSE:')
for (market,cal), g in rr.groupby(['market','calibration']):
 print(market,cal, 'tail',g.loc[g.lower_tail_gain.idxmax(),'distance'],'tracking',g.loc[g.tracking_rmse.idxmin(),'distance'])
print('Calibration stability winners:')
for market,g in ss.groupby('market'):
 print(market,g.loc[g.calibration_response.idxmin(),'distance'],'values',list(zip(g.distance, g.calibration_response.round(6))))
