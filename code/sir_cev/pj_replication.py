import os
"""Independent SIR-CEV Monte Carlo recreation of Pesenti--Jaimungal (2022, Appendix B.2).
Euler log-price and stochastic exponential; constant portfolio allocations; discounted SDF.
This is NOT the authors' implementation; compare published benchmark summary with MC uncertainty.
"""
from pathlib import Path
import numpy as np
from scipy.stats import norm
import pandas as pd, json, sys
OUT=Path(os.environ.get('REPLICATION_OUTPUT_DIR', Path(__file__).resolve().parent))
rho=np.array([[1,.25,.2],[.25,1,.3],[.2,.3,1.]])
chol=np.linalg.cholesky(rho)
mu=np.array([.05,.06]); sig=np.array([.2,.32]); beta=np.array([-.2,-.3]); weights=np.array([.2,.6,.1])
T=5.; r0=.02; kapP=kapQ=1.; thetap=.02; thetaq=.025; sigr=.02
S0=np.array([1.,2.]); a=kapP*thetap-kapQ*thetaq; b=kapP-kapQ

def simulate(n_paths=50000,n_steps=300,seed=20261109):
    rg=np.random.default_rng(seed); dt=T/n_steps
    logS=np.broadcast_to(np.log(S0),(n_paths,2)).copy()
    r=np.full(n_paths,r0); logx=np.zeros(n_paths); logz=np.zeros(n_paths)
    for k in range(n_steps):
        t=k*dt; B=-np.expm1(-kapQ*(T-t))/kapQ
        dW=(rg.standard_normal((n_paths,3))@chol.T)*np.sqrt(dt)
        vols=sig*np.exp(logS*beta)
        bondvol=-sigr*B
        pvol=np.column_stack((weights[0]*vols[:,0],weights[1]*vols[:,1],np.full(n_paths,weights[2]*bondvol)))
        variance=np.einsum('ni,ij,nj->n',pvol,rho,pvol)
        drift=r + weights[0]*(mu[0]-r) + weights[1]*(mu[1]-r) + weights[2]*(b*r-a)*B
        logx+=(drift-.5*variance)*dt+np.sum(pvol*dW,axis=1)
        # market price of Brownian risk under correlated driving factors
        rval=np.column_stack(((mu[0]-r)/vols[:,0],(mu[1]-r)/vols[:,1],np.full(n_paths,(a-b*r0)/sigr)))
        lam=np.linalg.solve(rho,rval.T).T
        varLam=np.einsum('ni,ij,nj->n',lam,rho,lam)
        logz+=-r*dt-.5*varLam*dt-np.sum(lam*dW,axis=1)
        logS+=(mu-.5*vols**2)*dt+vols*dW[:,:2]
        r+=kapP*(thetap-r)*dt+sigr*dW[:,2]
    X=np.exp(logx); zeta=np.exp(logz)
    return X,zeta

def summary(X,zeta):
    xsort=np.sort(X); n=len(X); low=xsort[:int(.1*n)].mean(); high=xsort[-int(.1*n):].mean()
    v={'n':n,'benchmark_tvar_10_risk':-low, 'benchmark_upper10_wealth':high,
       'return_mean':X.mean()-1,'return_sd':X.std(ddof=1),
       'discounted_benchmark_cost':np.mean(X*zeta),
       'mean_discount_factor':np.mean(zeta),
       'benchmark_mean_wealth':X.mean(),
       'benchmark_p01':np.quantile(X,.01),'benchmark_p99':np.quantile(X,.99)}
    return v
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--n',type=int,default=50000);parser.add_argument('--steps',type=int,default=300);parser.add_argument('--seed',type=int,default=20261109);args=parser.parse_args()
    X,z=simulate(args.n,args.steps,args.seed)
    vals=summary(X,z)
    np.savez_compressed(OUT/'pj_sircev_paths.npz',wealth=X,sdf=z)
    (OUT/'pj_benchmark_replication.json').write_text(json.dumps(vals,indent=2))
    print(json.dumps(vals,indent=2))
