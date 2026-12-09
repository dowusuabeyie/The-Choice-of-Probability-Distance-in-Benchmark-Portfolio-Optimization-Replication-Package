import os
"""Synthetic, one-factor complete-market conditional-copula comparison.
No market observations or historical prices enter the experiment.
Run: python part7_experiment.py
"""
import json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import minimize

OUT=Path(os.environ.get('REPLICATION_OUTPUT_DIR', Path(__file__).resolve().parent))
SEED=20261109
T=1.; rf=.025; mu=.075; sig=.20; delta=.60; x0=1.; alpha=.10
N=60; u=(np.arange(N)+.5)/N; du=1/N
z=norm.ppf(u); theta=(mu-rf)/sig
mb=np.log(x0)+(rf+delta*(mu-rf)-.5*(delta*sig)**2)*T
b=delta*sig*np.sqrt(T)
qB=np.exp(mb+b*z)
xi=np.exp(-rf*T-.5*theta**2*T-theta*np.sqrt(T)*z)
# exact common discretised budget; qB is feasible
budget=float(np.mean(xi*qB)); gamma=(u<=alpha).astype(float)/alpha
wt=(1+u)/1.5
stress_down=qB*(1-.05*(1-u))
stress_broad=qB*(1-.03)

def radius_penalty(d,name):
    if name=='W2': return np.mean(d*d)
    if name=='W3': return np.mean(np.abs(d)**3)
    if name=='weightedW2': return np.mean(wt*d*d)
    if name=='adaptive':
        h=np.sort(d*d)
        return .5*np.mean(d*d)+np.sum(h[N//2:])/N
    raise KeyError(name)

def radius(d,name):
    return radius_penalty(d,name)**(1/3 if name=='W3' else .5)

names=['W2','W3','weightedW2','adaptive']
calib={'down':stress_down-qB,'broad':stress_broad-qB}

def solve(name,scenario):
    rr=radius(calib[scenario],name)
    scale=rr**(3 if name=='W3' else 2)
    g=gamma/N
    bb=xi/N
    # starting at qB (budget equality, interior radius)
    if name!='adaptive':
      def fun(x): return -float(g@x)
      def jac(x): return -g
      def dc(x):
        d=x-qB
        if name=='W2': return 2*d/N
        if name=='W3': return 3*d*np.abs(d)/N
        if name=='weightedW2': return 2*wt*d/N
      con=[{'type':'ineq','fun':lambda x: (budget-bb@x)/budget,'jac':lambda x:-bb/budget},
           {'type':'ineq','fun':lambda x: (scale-radius_penalty(x-qB,name))/scale,'jac':lambda x:-dc(x)/scale},
           {'type':'ineq','fun':lambda x: x[1:]-x[:-1], 'jac':lambda x:np.diff(np.eye(N),axis=0)}]
      bounds=[(0,None)]*N
      x=qB.copy()
    else:
      # CVaR epigraph: penalty=.5 avg d^2 + avg of top half squared d.
      # variables (q,t,s) where s>=d^2-t, s>=0
      def fun(x): return -float(g@x[:N])
      def jac(x):
        out=np.zeros(2*N+1); out[:N]=-g; return out
      def pen(x):
        q=x[:N]; t=x[N]; s=x[N+1:]; return .5*np.mean((q-qB)**2)+.5*t+np.mean(s)
      def grad_pen(x):
        out=np.zeros_like(x);out[:N]=(x[:N]-qB)/N;out[N]=.5;out[N+1:]=1/N;return out
      def slack(x): return x[N+1:]-(x[:N]-qB)**2 + x[N]
      def jac_slack(x):
        arr=np.zeros((N,len(x))); k=np.arange(N);arr[k,k]=-2*(x[:N]-qB);arr[:,N]=1;arr[k,N+1+k]=1;return arr
      con=[{'type':'ineq','fun':lambda x: (budget-bb@x[:N])/budget,'jac':lambda x: np.r_[-bb/budget,np.zeros(N+1)]},
           {'type':'ineq','fun':lambda x: (scale-pen(x))/scale,'jac':lambda x:-grad_pen(x)/scale},
           {'type':'ineq','fun':slack,'jac':jac_slack},
           {'type':'ineq','fun':lambda x:x[1:N]-x[:N-1], 'jac':lambda x: np.pad(np.diff(np.eye(N),axis=0),((0,0),(0,N+1)))}]
      bounds=[(0,None)]*N+[(0,None)]+[(0,None)]*N
      x=np.r_[qB,0.,np.zeros(N)]
    result=minimize(fun,x,method='SLSQP',jac=jac,bounds=bounds,constraints=con,
                options={'maxiter':2200,'ftol':5e-11,'disp':False})
    q=result.x[:N]; d=q-qB
    budget_slack=budget-bb@q; penalty=radius_penalty(d,name)
    primerr=max(float(-budget_slack),float(penalty-scale), float(np.max(q[:-1]-q[1:])), float(-np.min(q)), 0.)
    obj=float(g@q)
    if primerr>1e-7 or not result.success:
      print('WARN',name,scenario,result.message,'primal',primerr, 'iters',result.nit)
    return dict(name=name,calibration=scenario,q=q, radius=rr,actual_radius=radius(d,name),
        budget_slack=budget_slack, objective=obj,solver=result.message,iterations=result.nit,primal_error=primerr)

if __name__=='__main__':
 import time
 tic=time.time(); sols=[]
 for sc in calib:
  for name in names:
   r=solve(name,sc);sols.append(r)
   print(name,sc,'obj',round(r['objective'],8),'r',round(r['radius'],7),
         'bslack',round(r['budget_slack'],8),'err',round(r['primal_error'],10),'iters',r['iterations'], 'seconds',int(time.time()-tic),flush=True)
 np.savez(OUT/'part7_solutions.npz',**{f"{r['calibration']}_{r['name']}":r['q'] for r in sols},u=u,qB=qB,xi=xi)
 

# Reporting and stress experiments. Kept separate from initial optimisation.
def payoff(uval,q):
    uval=np.asarray(uval)
    zval=norm.ppf(np.clip(uval,1e-14,1-1e-14))
    qbv=np.exp(mb+b*zval)
    qs=np.interp(uval,u,q)
    return np.where(uval<u[0],qbv+q[0]-qB[0],np.where(uval>u[-1],qbv+q[-1]-qB[-1],qs))

def continuous_price(q,ng=10000):
    from numpy.polynomial.legendre import leggauss
    # quadrature on Gaussian ranking (u) with near-endpoint correction using scipy quad
    from scipy.integrate import quad
    def integrand(v):
        vv=float(np.clip(v,1e-14,1-1e-14))
        zz=norm.ppf(vv)
        return np.exp(-rf*T-.5*theta**2*T-theta*zz)*float(payoff(vv,q))
    knots=np.r_[0,u,1.]
    total=0.; err=0.
    for lo,hi in zip(knots[:-1],knots[1:]):
      val,er=quad(integrand,lo,hi,epsabs=1.5e-10,epsrel=1.5e-10,limit=70)
      total+=val;err+=er
    return total,err

def continuous_radius(q,name,ng=40000):
    v=(np.arange(ng)+.5)/ng
    vv=payoff(v,q)
    bv=np.exp(mb+b*norm.ppf(v))
    dd=vv-bv
    if name=='W2': return np.sqrt(np.mean(dd**2))
    if name=='W3': return np.mean(abs(dd)**3)**(1/3)
    if name=='weightedW2': return np.sqrt(np.mean((1+v)/1.5*dd**2))
    if name=='adaptive': return np.sqrt(.5*np.mean(dd**2)+np.mean(np.sort(dd**2)[ng//2:])*.5)

if __name__=='__main__':
    for r0 in sols:
      c,e=continuous_price(r0['q'])
      rad=continuous_radius(r0['q'],r0['name'])
      print('CONT',r0['calibration'],r0['name'],'cost',round(c,8),'distance',round(rad,8),'radius',round(r0['radius'],8),'integration err',round(e,9),flush=True)

def make_corrected(r0):
    q=r0['q']; cost,err=continuous_price(q)
    shift=max(0,(cost-1)*np.exp(rf*T))
    # Correct by a constant amount of terminal wealth; this is a bond position.
    def f(v): return payoff(v,q)-shift
    grid=(np.arange(32000)+.5)/32000
    zz=norm.ppf(grid)
    dd=f(grid)-np.exp(mb+b*zz)
    nm=r0['name']
    if nm=='W2': rad=np.mean(dd**2)**.5
    elif nm=='W3': rad=np.mean(abs(dd)**3)**(1/3)
    elif nm=='weightedW2':rad=np.mean((1+grid)/1.5*dd**2)**.5
    else:
        h=np.sort(dd**2)
        rad=(.5*np.mean(dd**2)+np.sum(h[len(h)//2:])/len(h))**.5
    assert rad<=r0['radius']+2e-5,(nm,r0['calibration'],rad,r0['radius'])
    assert np.min(f(grid))>0
    return f,shift,rad,cost-np.exp(-rf*T)*shift,err

def run_reporting(sols):
    (OUT/'figures').mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'serif','font.size':9,'axes.linewidth':0.8,
                         'xtick.direction':'in','ytick.direction':'in',
                         'xtick.major.width':0.8,'ytick.major.width':0.8})
    rng=np.random.default_rng(SEED)
    Z=rng.normal(size=140000)
    result=[]; cert=[]; profiles={}
    for r0 in sols:
        f,shift,dist,cost,err=make_corrected(r0)
        cert.append(dict(calibration=r0['calibration'],distance=r0['name'],radius=r0['radius'],
            continuous_radius=dist,pricing_adjustment=shift,continuous_discounted_cost=cost,
            grid_primal_residual=r0['primal_error'],iterations=r0['iterations'],solver_status=r0['solver']))
        profiles[(r0['calibration'],r0['name'])]=(r0,f)
    # Three physical-drift regimes, identical volatility and Q-pricing distribution
    for muv,label in [(mu,'Baseline'),(.015,'Low drift'),(.115,'High drift')]:
       shifts=delta*(muv-mu)*T
       xbenchmark=np.exp(mb+shifts+b*Z)
       u0=norm.cdf(Z+shifts/b)
       # gamma is lower-tail 10% wealth (not loss)
       qbench10=np.mean(np.sort(xbenchmark)[:len(Z)//10])
       for scen in calib:
         for nm in names:
           r0,f=profiles[(scen,nm)]
           x=f(u0)
           diff=x-xbenchmark
           short=np.maximum(-diff,0)
           # Tail excess: worst 5% of shortfall, not deviation averaged by wealth rank
           tailshort=np.mean(np.sort(short)[-len(Z)//20:])
           qlow=np.mean(np.sort(x)[:len(Z)//10])
           result.append(dict(regime=label,drift=muv,calibration=scen,distance=nm,
              tail_mean10=qlow,benchmark_tail_mean10=qbench10,tail_gain=qlow-qbench10,
              mean_wealth=float(np.mean(x)),benchmark_mean=float(np.mean(xbenchmark)),
              fifth_percentile=float(np.quantile(x,.05)),
              tracking_rmse=float(np.sqrt(np.mean(diff*diff))),
              underperform_probability=float(np.mean(diff<0)),
              tracking_shortfall_es95=tailshort,
              expected_tracking_shortfall=float(np.mean(short)),
              price=next(a['continuous_discounted_cost'] for a in cert if a['calibration']==scen and a['distance']==nm)))
    pd.DataFrame(result).to_csv(OUT/'part7_market_results.csv',index=False,float_format='%.10g')
    pd.DataFrame(cert).to_csv(OUT/'part7_certificates.csv',index=False,float_format='%.12g')
    # An exact countermonotonic copula infeasibility diagnostic for the same market.
    extra=np.exp(2*delta*(mu-rf)*T)-1
    normxi=np.exp(-rf*T+.5*theta**2*T)
    lowerbound_w2=extra/normxi
    lowerbound_adaptive=np.sqrt(.5)*lowerbound_w2
    result_summary={'T':T,'rf':rf,'mu':mu,'sigma':sig,'equity_weight':delta,
        'physical_scenarios':[mu,.015,.115],'tail_probability':alpha,
        'pricing_budget_exact':1.,'grid_budget':budget,
        'countermonotone_benchmark_cost':float(1+extra),
        'countermonotone_min_W2_radius_lower_bound':float(lowerbound_w2),
        'countermonotone_min_adaptive_radius_lower_bound':float(lowerbound_adaptive),
        'n_grid':N,'n_holdout_scenarios':len(Z),'simulation_seed':SEED,
        'sample_type':'synthetic Gaussian one-factor market, no historical data',
        'cost_and_radii_checks':cert}
    (OUT/'part7_diagnostics.json').write_text(json.dumps(result_summary,indent=2,default=float))
    # vector visualizations
    grid=np.linspace(.001,.999,500)
    qb=np.exp(mb+b*norm.ppf(grid))
    fig,axes=plt.subplots(1,2,figsize=(11,4.2))
    palette={'W2':'#172B3A','W3':'#1B777E','weightedW2':'#BA6847','adaptive':'#6B5D87'}
    for j,sc in enumerate(calib):
        ax=axes[j]
        ax.plot(grid,qb,color='#8A969E',linestyle='--',label='Benchmark',linewidth=1.2)
        for nm in names:
            _,f=profiles[(sc,nm)]
            ax.plot(grid,f(grid),label=nm,color=palette[nm],linewidth=1.2)
        ax.set_title('Lower-tail stress calibration' if sc=='down' else 'Broad stress calibration')
        ax.set_xlabel('Benchmark percentile rank');ax.set_ylabel('Terminal wealth')
        ax.set_xlim(0,1);ax.grid(alpha=.15)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=5,loc='lower center',bbox_to_anchor=(.5,-.02),frameon=False)
    fig.tight_layout(rect=(0,.08,1,1))
    fig.savefig(OUT/'figures/part7_wealth_quantiles.pdf',bbox_inches='tight')
    plt.close(fig)
    # compare tracking vs tail gain under both calibration rules
    df=pd.DataFrame(result)
    fig,ax=plt.subplots(figsize=(7.3,4.4))
    for sc,marker in [('down','o'),('broad','s')]:
      d=df[(df.regime=='Baseline')&(df.calibration==sc)]
      for _,row in d.iterrows():
        nm=row['distance'];col=palette[nm]
        ax.scatter(row['tracking_rmse'],row['tail_gain'],marker=marker,color=col,s=60)
        offsets={('down','W2'):(-46,11),('down','adaptive'):(7,-10),
                 ('broad','adaptive'):(8,-9),('down','weightedW2'):(8,6),
                 ('broad','W2'):(8,5),('broad','weightedW2'):(-88,6)}
        ax.annotate(nm+(' (L)' if sc=='down' else ' (B)'),(row['tracking_rmse'],row['tail_gain']),
                    xytext=offsets.get((sc,nm),(5,6)),textcoords='offset points',fontsize=7)
    ax.set_xlabel('RMS benchmark tracking error');ax.set_ylabel('Gain in worst-decile mean wealth')
    ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'figures/part7_frontier.pdf',bbox_inches='tight');plt.close(fig)
    return pd.DataFrame(result),pd.DataFrame(cert),result_summary

if __name__=='__main__':
    df,checks,diag=run_reporting(sols)
    print('\nCERTIFICATIONS\n',checks[['calibration','distance','radius','continuous_radius','pricing_adjustment','continuous_discounted_cost']].to_string(index=False,float_format=lambda x:f'{x:.7f}'))
    print('\nBASELINE RESULTS\n',df[df.regime=='Baseline'][['calibration','distance','tail_gain','tracking_rmse','underperform_probability','tracking_shortfall_es95']].to_string(index=False,float_format=lambda x:f'{x:.5f}'))
    print('\nCOPULA INFEASIBILITY W2 BOUND',diag['countermonotone_min_W2_radius_lower_bound'])

# Replicated Monte Carlo standard errors for paired lower-tail gains.
def mc_precision(sols, nrep=16, nper=12000):
    g=np.random.default_rng(SEED+13)
    rows=[]
    solution={(r['calibration'],r['name']):make_corrected(r)[0] for r in sols}
    for scen in ['down','broad']:
      for nm in names:
        vals=[]
        f=solution[(scen,nm)]
        for j in range(nrep):
            zsam=g.normal(size=nper)
            U=norm.cdf(zsam)
            bv=np.exp(mb+b*zsam)
            qv=f(U)
            k=nper//10
            vals.append(float(np.mean(np.partition(qv,k)[:k])-np.mean(np.partition(bv,k)[:k])))
        rows.append(dict(calibration=scen,distance=nm,mc_paired_gain_se=float(np.std(vals,ddof=1)/np.sqrt(nrep)),mc_paired_gain_mean=float(np.mean(vals)),n_rep=nrep,n_per_rep=nper))
    pd.DataFrame(rows).to_csv(OUT/'part7_mc_precision.csv',index=False)
    return pd.DataFrame(rows)

if __name__=='__main__':
    se=mc_precision(sols)
    print('\nPRECISION\n',se.to_string(index=False,float_format=lambda x:'%.7f'%x))
    # Stability across tolerance calibrations
    solq={(r['calibration'],r['name']):r['q'] for r in sols}
    st=[]
    for nm in names:
        dd=solq[('down',nm)]-solq[('broad',nm)]
        st.append(dict(distance=nm,calibration_perturbation_L2=float(np.sqrt(np.mean(dd**2)))))
    pd.DataFrame(st).to_csv(OUT/'part7_calibration_stability.csv',index=False)
    print('\nSTABILITY\n',pd.DataFrame(st).to_string(index=False))
