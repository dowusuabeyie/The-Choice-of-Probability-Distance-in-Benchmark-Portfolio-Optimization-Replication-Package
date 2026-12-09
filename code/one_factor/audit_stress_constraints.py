import os
"""Independent post-shift distance audit for original simulation; not historic returns."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import norm
import part7_experiment as E
p=Path(os.environ.get('REPLICATION_OUTPUT_DIR', Path(__file__).resolve().parent))
z=np.load(p/'part7_solutions.npz')
rows=[]
for cal in ('down','broad'):
  for nm in E.names:
    q=z[f'{cal}_{nm}']
    r0={'name':nm,'q':q,'calibration':cal,'radius':E.radius(E.calib[cal],nm)}
    f,shift,rad,price,err=E.make_corrected(r0)
    target=E.radius(E.calib[cal],nm)
    for mu in [0.015,0.075,0.115]:
      # Gaussian quadrature of uniform physical rank for stability: integration deterministic
      ranks=(np.arange(50000)+.5)/50000
      zz=norm.ppf(ranks)
      statez=zz+(E.delta*(mu-E.mu)*E.T)/(E.delta*E.sig*np.sqrt(E.T))
      uval=norm.cdf(statez)
      bcur=np.exp(E.mb+E.delta*(mu-E.mu)*E.T+E.b*zz)
      diff=f(uval)-bcur
      if nm=='W2': d=np.mean(diff**2)**.5
      elif nm=='W3': d=np.mean(abs(diff)**3)**(1/3)
      elif nm=='weightedW2': d=np.mean(((1+ranks)/1.5)*diff**2)**.5
      else: d=(.5*np.mean(diff**2)+np.sum(np.sort(diff**2)[25000:])/50000)**.5
      rows.append({'calibration':cal,'distance':nm,'physical_drift':mu,'initial_radius':target,'shifted_distance':d,'ratio':d/target,'distance_constraint_holds_postshift':d<=target+1e-6})
df=pd.DataFrame(rows)
df.to_csv(p/'audit_postshift_distance.csv',index=False)
print(df.to_string(index=False,float_format=lambda a:f'{a:.6f}'))
