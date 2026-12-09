import os
"""Conditional CoIn-copula quantile optimization on independently reproduced Pesenti–Jaimungal SIR-CEV paths.
Calibration: published Appendices B.2, T=5, 0.2/0.6/0.1 benchmark weights.
Risk measures: TVaR 10% and joint tail/mean alpha-beta gamma from paper.
Distance radii: 0.1, 0.0316227766 (paper Table 2 eps2=0.01,0.001).
Original code repository: https://github.com/sebjai/Portfolio-Wasserstein-Ball
This file is independently constructed, not the authors' original notebook.
"""
from pathlib import Path
import numpy as np, scipy
import pandas as pd
from scipy.optimize import minimize
from pj_replication import mu,sig,beta,rho,weights,T,r0,kapP,kapQ,thetap,thetaq,sigr
import sys, json, time
BASE=Path(os.environ.get('REPLICATION_OUTPUT_DIR', Path(__file__).resolve().parent))
N=int(os.environ.get("REPLICATION_GRID", "60")); CUTOFF=.25; alpha=.10
D=np.load(BASE/'pj_sircev_paths.npz');X=D['wealth']; Z=D['sdf']; m=len(X)
rng=np.random.default_rng(111)
# independent empirical ranks of benchmark wealth, uniform quantile order
ordB=np.argsort(X,kind='stable')
UB=np.empty(m);UB[ordB]=(np.arange(m)+.5)/m
# Approximate conditional CDF of stochastic discount factor given benchmark rank:
# divide benchmark-rank space into bins and calculate SDF conditional ranks within each bin.
NCOND=40
v=UB.copy()
for j in range(NCOND):
    mask=np.where((UB>=j/NCOND)&(UB<(j+1)/NCOND))[0]
    if len(mask)==0:continue
    if (j+.5)/NCOND <= CUTOFF:
        rankorder=np.argsort(Z[mask],kind='stable')
        ranks=np.empty(len(mask));ranks[rankorder]=(np.arange(len(mask))+.5)/len(mask)
        v[mask]=CUTOFF*(1-ranks)
# Empirical V distribution should be uniform; preserve exact mass via sorting V
ordV=np.argsort(v,kind='stable')
NQ=N
idxsplits=np.array_split(ordB,NQ)
qB=np.array([np.mean(X[ids]) for ids in idxsplits])
idxsplitsV=np.array_split(ordV,NQ)
xi=np.array([np.mean(Z[ids]) for ids in idxsplitsV])
u=(np.arange(NQ)+.5)/NQ
masses=np.array([len(ids)/m for ids in idxsplitsV]); assert abs(masses.sum()-1)<1e-14
assert np.all(np.diff(qB)>=0)
budget=1.0
costB_given_c=float(np.dot(masses*xi,qB))
# eta integral alpha beta: alpha=beta=.1, p=.75 -> 0.30
gamma_tvar=(u<=alpha).astype(float)/alpha
gamma_mix=(.75*(u<=alpha)+.25*(u>alpha))/(.75*alpha+.25*(1-alpha))
gammas={'TVaR10':gamma_tvar,'TVaR_and_mean':gamma_mix}
wt=(1+u)/1.5
names=['W2','W3','weightedW2','adaptive']

def penalty(d,nm):
    if nm=='W2':return np.dot(masses,d*d)
    if nm=='W3':return np.dot(masses,np.abs(d)**3)
    if nm=='weightedW2':return np.dot(masses*wt,d*d)
    if nm=='adaptive':
        # For equal-mass bins and N even: .5 E d^2 + E d^2 on highest half, metric normalised.
        return .5*np.dot(masses,d*d) + np.sum(np.sort(d*d)[NQ//2:])/NQ

def radius(d,nm):return penalty(d,nm)**(1/3 if nm=='W3' else .5)


def optim(nm,risk,eps,maxiter=1250):
    gamma=gammas[risk]; obj=masses*gamma; b=masses*xi
    penmax=eps**(3 if nm=='W3' else 2)
    def monot(x):return np.diff(x[:NQ])
    def monotjac(x):
        a=np.zeros((NQ-1,len(x))); i=np.arange(NQ-1);a[i,i]=-1;a[i,i+1]=1;return a
    if nm!='adaptive':
        def f(x):return -obj@x
        def fj(x):return -obj
        def dpen(x):
            d=x-qB
            if nm=='W2':return 2*masses*d
            if nm=='W3':return 3*masses*d*np.abs(d)
            return 2*masses*wt*d
        con=[{'type':'ineq','fun':lambda x: (budget-b@x),'jac':lambda x:-b},
             {'type':'ineq','fun':lambda x:(penmax-penalty(x-qB,nm))/penmax,'jac':lambda x:-dpen(x)/penmax},
             {'type':'ineq','fun':monot,'jac':monotjac}]
        x=qB.copy();bounds=[(0,None)]*NQ
    else:
        # epigraph for largest half of squared quantile displacements
        def f(x):return -obj@x[:NQ]
        def fj(x):return np.r_[-obj,np.zeros(NQ+1)]
        def epipen(x):return .5*np.dot(masses,(x[:NQ]-qB)**2)+.5*x[NQ]+np.sum(masses*x[NQ+1:])
        def epijac(x):return np.r_[masses*(x[:NQ]-qB),.5,masses]
        def slacks(x):return x[NQ+1:] -(x[:NQ]-qB)**2+x[NQ]
        def sjac(x):
            a=np.zeros((NQ,len(x)));i=np.arange(NQ);a[i,i]=-2*(x[:NQ]-qB);a[:,NQ]=1;a[i,NQ+1+i]=1;return a
        con=[{'type':'ineq','fun':lambda x: (budget-b@x[:NQ]),'jac':lambda x:np.r_[-b,np.zeros(NQ+1)]},
             {'type':'ineq','fun':lambda x:(penmax-epipen(x))/penmax,'jac':lambda x:-epijac(x)/penmax},
             {'type':'ineq','fun':slacks,'jac':sjac},
             {'type':'ineq','fun':monot,'jac':monotjac}]
        x=np.r_[qB,0.,np.zeros(NQ)];bounds=[(0,None)]*(2*NQ+1)
    res=minimize(f,x,method='SLSQP',jac=fj,bounds=bounds,constraints=con,options={'maxiter':maxiter,'ftol':1e-10,'disp':False})
    q=res.x[:NQ].copy()
    d=q-qB
    rad=radius(d,nm)
    cost=float(b@q)
    mono_viol=float(max(np.max(-np.diff(q)),0))
    penal_viol=max(0,rad-eps)
    budget_viol=max(0,cost-budget)
    primal=max(mono_viol,penal_viol,budget_viol,max(0,-np.min(q)))
    # conditional state-by-state benchmark tracking
    # q_i mapping through ordered V, benchmark X real scenarios
    qstate=np.empty(m)
    for j,ids in enumerate(idxsplitsV):qstate[ids]=q[j]
    track=np.sqrt(np.mean((qstate-X)**2))
    under=np.mean(qstate<X)
    worst_shortfall=np.mean(np.sort(np.maximum(X-qstate,0))[-int(.05*m):])
    return dict(q=q,risk=risk,metric=nm,epsilon=eps,opt_risk=-float(obj@q),
        opt_worst_decile=float((masses*gamma_tvar)@q),opt_mean=float(masses@q),
        price=cost,threshold=eps,actual_metric=rad,common_W2=float(np.sqrt(masses@(d*d))),
        tracking_rmse=float(track),underperf_probability=float(under),
        tracking_shortfall_es95=float(worst_shortfall),budget_slack=float(budget-cost),
        solver_success=res.success,iterations=res.nit,primal_residual=primal,solver_message=str(res.message))

def main():
    print('Simulated benchmark: mean %.6f, std %.6f, tail %.6f, original price %.6f, CoIn price %.6f'%(X.mean(),X.std(),np.mean(np.sort(X)[:int(.1*m)]),np.mean(Z*X),costB_given_c),flush=True)
    print('V uniform mean',v.mean(), 'frac<=.25',np.mean(v<=.25),flush=True)
    rows=[]; sols={}
    for risk,eps in [('TVaR10',.1),('TVaR10',.03162277660168379),('TVaR_and_mean',.1)]:
        for nm in names:
            t=time.time(); r=optim(nm,risk,eps)
            sols[f'{risk}_{nm}_{eps:.5f}']=r.pop('q')
            rows.append(r)
            print('RESULT',risk,nm,'eps',eps,'TVaR',round(r['opt_worst_decile'],5),'risk',round(r['opt_risk'],5),'price',round(r['price'],6),'rad',round(r['actual_metric'],6),'tracking',round(r['tracking_rmse'],5),'error',round(r['primal_residual'],9),'success',r['solver_success'],'time',round(time.time()-t,1),flush=True)
    out=pd.DataFrame(rows)
    out.to_csv(BASE/'pj_extension_results.csv',index=False)
    np.savez_compressed(BASE/'pj_extension_quantiles.npz',qB=qB,xi=xi,u=u,masses=masses,**sols)
    mdata=dict(n_paths=int(m),n_steps=300,seed=int(os.environ.get('REPLICATION_SEED','20261109')),model='SIR-CEV as specified in Pesenti and Jaimungal (2023) Appendix B.2',CoIn_cutoff=CUTOFF,conditional_bin_count=NCOND,n_quantile_bins=NQ,
        parameters={'mu':mu.tolist(),'sigma':sig.tolist(),'beta':beta.tolist(),'rho':rho.tolist(),'benchmark_weights':weights.tolist(),'T':T,'riskfree_start':r0,'P_kappa':kapP,'P_theta':thetap,'Q_kappa':kapQ,'Q_theta':thetaq,'rate_vol':sigr},
        costs={'benchmark_cost_P_original':float(np.mean(Z*X)), 'price_of_benchmark_quantile_under_CoIn':costB_given_c,'budget':budget},
        radii='common cash-shift equivalent: all distance metrics give epsilon for constant perturbation epsilon',
        code_status='Independent reproduction; differs from original notebook implementation and Monte Carlo seed')
    (BASE/'pj_extension_metadata.json').write_text(json.dumps(mdata,indent=2))
    return out
if __name__=='__main__':main()
