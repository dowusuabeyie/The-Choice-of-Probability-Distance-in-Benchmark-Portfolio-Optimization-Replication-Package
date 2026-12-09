import os
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import part7_experiment as E
p=Path(os.environ.get('REPLICATION_OUTPUT_DIR', Path(__file__).resolve().parent))
z=np.load(p/'part7_solutions.npz')
ranks=(np.arange(40000)+.5)/40000
zz=norm.ppf(ranks)
muvals=np.linspace(0.0,.14,29)
rows=[]
for cal in ('down','broad'):
 for nm in E.names:
  q=z[f'{cal}_{nm}'];rad=E.radius(E.calib[cal],nm)
  f,*_=E.make_corrected({'name':nm,'q':q,'radius':rad,'calibration':cal})
  for muv in muvals:
   shift=E.delta*(muv-E.mu)*E.T
   uval=norm.cdf(zz+shift/E.b)
   bcur=np.exp(E.mb+shift+E.b*zz)
   diff=f(uval)-bcur
   if nm=='W2': d=np.mean(diff**2)**.5
   elif nm=='W3':d=np.mean(abs(diff)**3)**(1/3)
   elif nm=='weightedW2':d=np.mean((1+ranks)/1.5*diff**2)**.5
   else:d=(.5*np.mean(diff**2)+sum(np.sort(diff**2)[len(diff)//2:])/len(diff))**.5
   rows.append(dict(calibration=cal,distance=nm,physical_drift=muv,ratio=d/rad, shifted_distance=d))
df=pd.DataFrame(rows)
df.to_csv(p/'audit_stress_curve.csv',index=False)
plt.rcParams.update({'font.family':'serif','font.size':9,'axes.linewidth':.8,'xtick.direction':'in','ytick.direction':'in'})
colors={'W2':'#172B3A','W3':'#1B777E','weightedW2':'#BA6847','adaptive':'#6B5D87'}
fig,axes=plt.subplots(1,2,figsize=(9.2,3.6),sharey=True)
for ax,cal in zip(axes,['down','broad']):
 for nm in E.names:
  d=df[(df.calibration==cal)&(df.distance==nm)]
  ax.plot(d.physical_drift,d.ratio,label=nm,color=colors[nm],linewidth=1.1)
 ax.axhline(1,color='#8A969E',lw=.8,ls='--')
 ax.axvline(E.mu,color='#8A969E',lw=.8,ls=':')
 ax.set_title('Lower-tail calibration' if cal=='down' else 'Broad calibration')
 ax.set_xlabel('Physical annual drift')
 ax.set_xlim(muvals[0],muvals[-1])
 ax.grid(alpha=.12)
axes[0].set_ylabel('Shifted distance / original tolerance')
fig.legend(loc='lower center',ncol=4,bbox_to_anchor=(.5,-.05),frameon=False)
fig.tight_layout(rect=(0,.10,1,1))
(p/'figures').mkdir(parents=True, exist_ok=True)
fig.savefig(p/'figures/part7_stress_radius.pdf',bbox_inches='tight')
plt.close(fig)
print('saved',len(df), 'ratios',df.ratio.min(),df.ratio.max())
