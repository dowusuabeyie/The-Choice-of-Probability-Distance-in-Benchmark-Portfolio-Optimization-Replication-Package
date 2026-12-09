import os
"""Economic stress calibration on original P&J SIR-CEV/CoIn model, same shocks as main manuscript."""
import numpy as np,pandas as pd
from pathlib import Path
from pj_distance_extension import qB,u,names,optim,radius,NQ
OUT=Path(os.environ.get('REPLICATION_OUTPUT_DIR', Path(__file__).resolve().parent))
stress={'lower_tail':qB*(1-.05*(1-u)),'broad':.97*qB}
rows=[]; qsol={}
for label,qs in stress.items():
    for nm in names:
        eps=radius(qs-qB,nm)
        r=optim(nm,'TVaR10',eps)
        qsol[(label,nm)]=r.pop('q')
        r['stress']=label;rows.append(r)
changes=[]
for nm in names:
    d=qsol[('lower_tail',nm)]-qsol[('broad',nm)]
    changes.append({'metric':nm,'calibration_response_l2':np.sqrt(np.mean(d*d)),
      'radius_lower_tail':next(r['epsilon'] for r in rows if r['metric']==nm and r['stress']=='lower_tail'),
      'radius_broad':next(r['epsilon'] for r in rows if r['metric']==nm and r['stress']=='broad')})
pd.DataFrame(rows).to_csv(OUT/'pj_stress_results.csv',index=False)
pd.DataFrame(changes).to_csv(OUT/'pj_stress_stability.csv',index=False)
np.savez_compressed(OUT/'pj_stress_quantiles.npz',**{f'{s}_{nm}':q for (s,nm),q in qsol.items()})
print(pd.DataFrame(rows)[['stress','metric','epsilon','opt_worst_decile','tracking_rmse','price','primal_residual']].to_string(index=False))
print('CALIBRATION RESPONSE\n'+pd.DataFrame(changes).to_string(index=False))
