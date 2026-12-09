import os
"""Independent mesh-resolution sensitivity for the eight finite programme optima."""
from pathlib import Path
import pandas as pd
SRC=Path(__file__).with_name('part7_experiment.py').read_text()
records=[]
stability=[]
for n in (40,60,80,120):
    # Execute the identical code with a different midpoint count.
    namespace={'__name__':'mesh_submodule','__file__':str(Path(__file__).with_name('part7_experiment.py'))}
    exec(compile(SRC.replace('N=60; u=',f'N={n}; u=',1),'part7_experiment.py','exec'),namespace)
    mesh_solutions={}
    for scen in ('down','broad'):
      for name in ('W2','W3','weightedW2','adaptive'):
         r=namespace['solve'](name,scen)
         mesh_solutions[(scen,name)]=r['q']
         records.append({'grid':n,'calibration':scen,'distance':name,'objective':r['objective'],
                 'constraint_violation':r['primal_error'],'iterations':r['iterations'],
                 'solver_status':r['solver']})
    for name in ('W2','W3','weightedW2','adaptive'):
       import numpy as np
       dd=mesh_solutions[('down',name)]-mesh_solutions[('broad',name)]
       stability.append(dict(grid=n,distance=name,calibration_change_L2=float(np.mean(dd*dd)**.5)))
df=pd.DataFrame(records)
out=Path(os.environ.get('REPLICATION_OUTPUT_DIR', Path(__file__).resolve().parent))/'part7_mesh_refinement.csv'
df.to_csv(out,index=False)
print(df.pivot_table(index=['calibration','distance'],columns='grid',values='objective').round(7).to_string())
print('max residual:',df.constraint_violation.max())
print('solver successes:',(df.solver_status=='Optimization terminated successfully').sum(),'/',len(df))

pd.DataFrame(stability).to_csv(Path(os.environ.get('REPLICATION_OUTPUT_DIR', Path(__file__).resolve().parent))/'part7_mesh_stability.csv',index=False)
print(pd.DataFrame(stability).pivot_table(index='distance',columns='grid',values='calibration_change_L2').round(6).to_string())
