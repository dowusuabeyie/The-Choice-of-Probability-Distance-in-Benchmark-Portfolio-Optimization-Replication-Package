#!/usr/bin/env python3
"""Reproducible finite-quantile verification for Appendix C.
Requires only numpy and scipy; no network/data dependency.
All numerical values are for the analytical market example.
"""
import os
import json, math
from pathlib import Path
import numpy as np
from scipy.optimize import brentq, minimize

ROOT=Path(os.environ.get('REPLICATION_OUTPUT_DIR', Path(__file__).resolve().parent))
m0, M0 = 0.5, 1.5
alpha = (1 - m0)/(M0-m0)
E = 1/24

def grid(N):
    u=(np.arange(N)+0.5)/N
    b=u; gamma=2*u; xi=9/8-u/4; xB=7/12
    return u,b,gamma,xi,xB

def avg(x):return float(np.mean(x))

def envelope_squared(delta):
    h=np.sort(np.asarray(delta)**2)[::-1]
    z=alpha*len(h)
    k=int(np.floor(z)); rem=z-k
    top=(np.sum(h[:k])+(rem*h[k] if k<len(h) else 0))/len(h)
    return m0*avg(h)+(M0-m0)*top

def least_favourable_weights(gamma):
    # Solves min mean(gamma**2/w) with m0<=w<=M0, mean(w)=1.
    def f(c):return avg(np.clip(gamma/c,m0,M0))-1
    c=brentq(f,1e-10,1e6,xtol=2e-14)
    w=np.clip(gamma/c,m0,M0)
    return w,c

def analytic_opt(N):
    u,b,gamma,xi,xB=grid(N)
    w,c=least_favourable_weights(gamma)
    A=avg(gamma**2/w)
    shape=gamma/w/np.sqrt(A)
    stress=math.sqrt(3)*E*u
    radius_adapt=math.sqrt(envelope_squared(stress))
    dadapt=radius_adapt*shape
    d2=E*gamma/math.sqrt(avg(gamma**2))
    d3rad=avg(np.abs(stress)**3)**(1/3)
    pprime=1.5
    d3=d3rad*(gamma**0.5)/(avg(gamma**pprime)**(1/3)) # denominator ||gamma||_1.5 ^(.5)=(avg gamma^1.5)^(1/3)
    wfixed=1+u
    wfixrad=math.sqrt(avg(wfixed*stress**2))
    dfix=wfixrad*gamma/wfixed/math.sqrt(avg(gamma**2/wfixed))
    cases={'W2':(d2,E),'W3':(d3,d3rad),'weighted_W2':(dfix,wfixrad),'adaptive':(dadapt,radius_adapt)}
    rows=[]
    for name,(d,rad) in cases.items():
        q=b+d
        dist={'W2':math.sqrt(avg(d*d)),
              'W3':avg(abs(d)**3)**(1/3),
              'weighted_W2':math.sqrt(avg(wfixed*d*d)),
              'adaptive':math.sqrt(envelope_squared(d))}[name]
        budget=avg(xi*q)
        risk=-avg(gamma*q)
        rows.append({'method':name,'radius':rad,'distance':dist,'risk':risk,
                     'risk_gain':avg(gamma*d),'budget':budget,
                     'budget_slack':xB-budget,'min_step':float(np.min(np.diff(q))),
                     'norm_dist_from_stress':math.sqrt(avg((d-stress)**2))})
    # analytic portfolio/dual-primal equality from capped weight saddle point
    dual_gap=radius_adapt*math.sqrt(A)-avg(gamma*dadapt)
    actual_norm=math.sqrt(envelope_squared(dadapt))
    return rows, {'N':N,'c':c,'A':A,'dual_gap':dual_gap,'adapt_distance_gap':actual_norm-radius_adapt,
                  'stress_radius_adapt':radius_adapt}, (u,stress,{'W2':d2,'W3':d3,'weighted_W2':dfix,'adaptive':dadapt})

def fixed_weight_regularized(N,eta):
    u,b,gamma,xi,xB=grid(N)
    tau=0.15
    w=1+0.30*u
    v=w+eta*np.sin(2*np.pi*u)
    r=E
    def solve(weight):
        def calc(lamb):
            d=gamma/(tau+2*lamb*weight)
            return avg(weight*d*d)-r*r
        lam=brentq(calc,1e-9,1e9)
        d=gamma/(tau+2*lam*weight)
        return d
    d1=solve(w);d2=solve(v)
    err=math.sqrt(avg((d1-d2)**2))
    eta_inf=float(np.max(abs(w-v)))
    mm=float(min(np.min(w),np.min(v)))
    bound=(E/math.sqrt(mm))*(1-1/math.sqrt(1+eta_inf/mm))
    # stronger bound from Section 4 with q0=b (budget feasible) and its delta set
    # L is ||gamma|| + tau(R+||b||), note ||q||<=||b||+E/sqrt(mm)
    R=2*math.sqrt(avg(b*b))+E/math.sqrt(mm)
    L=math.sqrt(avg(gamma*gamma))+tau*R
    bnd=bound+2*math.sqrt(L*bound/tau)
    return {'N':N,'eta':eta,'observed_L2':err,'proved_bound':bnd,
            'min_step_w':float(np.min(np.diff(b+d1))),
            'min_step_v':float(np.min(np.diff(b+d2))),
            'budget_slack_w':xB-avg(xi*(b+d1)),
            'budget_slack_v':xB-avg(xi*(b+d2))}

def generic_slsqp(N=16,tau=0.):
    # Independent convex epigraph implementation; x=(q_0..q_{n-1},t,s_0..s_{n-1}).
    u,b,gamma,xi,xB=grid(N)
    q0=b+0.8*E*np.sqrt(3)*u
    d0=q0-b
    t0=float(np.median(d0*d0))
    s0=np.maximum(d0*d0-t0,0)+1e-5
    rad=math.sqrt(envelope_squared(math.sqrt(3)*E*u))
    x0=np.r_[q0,t0,s0]
    def obj(x):
        q=x[:N]
        return -avg(gamma*q)+tau/2*avg((q-b)**2)
    def jac(x):
        ans=np.zeros(2*N+1)
        ans[:N]=(-gamma+tau*(x[:N]-b))/N
        return ans
    def constr(x):
        q=x[:N];t=x[N];s=x[N+1:]
        d=q-b
        return np.r_[np.diff(q), q, xB-avg(xi*q), s-d*d+t,
                     rad**2-m0*avg(d*d)-(M0-m0)*(alpha*t+avg(s))]
    cons={'type':'ineq','fun':constr}
    bounds=[(0,None)]*N+[(0,None)]+[(0,None)]*N
    ans=minimize(obj,x0,jac=jac,method='SLSQP',bounds=bounds,constraints=cons,
                  options={'ftol':1e-11,'maxiter':1800,'disp':False})
    q=ans.x[:N]
    d=q-b
    wstar,_=least_favourable_weights(gamma)
    A=avg(gamma*gamma/wstar)
    dtheory=rad*gamma/wstar/math.sqrt(A)
    err=math.sqrt(avg((d-dtheory)**2))
    return {'N':N,'success':bool(ans.success),'message':str(ans.message),
            'iterations':int(ans.nit),'max_constraint_violation':max(0.,float(-min(constr(ans.x)))),
            'error_vs_unregularized_analytic':err,'regularization_tau':tau,
            'objective':float(ans.fun),'budget_slack':float(xB-avg(xi*q))}

if __name__=='__main__':
    rows=[]; diagnostics=[]
    for N in [16,32,64,128,256,512,1024,4096]:
        r,diag,_=analytic_opt(N); diagnostics.append(diag)
        if N in [16,64,256,1024,4096]:
            rows.extend([{'N':N,**item} for item in r])
    # Check continuous formula for adaptive unregularized saddle point: c=1, A=19/18.
    assert abs(diagnostics[-1]['c']-1)<1e-6
    assert abs(diagnostics[-1]['A']-19/18)<1e-6
    assert max(abs(d['dual_gap']) for d in diagnostics)<1e-9
    assert max(abs(d['adapt_distance_gap']) for d in diagnostics)<1e-9
    assert all(x['budget_slack']>0 and x['min_step']>0 for x in rows)
    reg=[fixed_weight_regularized(512,z) for z in (0.005,0.01,0.02,0.04)]
    assert all(x['observed_L2']<=x['proved_bound'] and x['min_step_w']>0 and x['min_step_v']>0 for x in reg)
    out={'cases':rows,'diagnostics':diagnostics,'weight_perturbations':reg}
    # Independent SLSQP epigraph is numerical-only check (if solver succeeds).
    out['generic_solver']=[generic_slsqp(n) for n in [8,16,24,32,48]]
    assert all(x['success'] and x['max_constraint_violation']<1e-9 and x['error_vs_unregularized_analytic']<1e-6 for x in out['generic_solver'])
    out['regularized_solver']=[generic_slsqp(24,tau=.04)]
    ROOT.joinpath('part6_verification.json').write_text(json.dumps(out,indent=2))
    print('Adaptive exact: c = 1, A = 19/18')
    print('Midpoint convergence (N, |A-19/18|, |c-1|):')
    for d in diagnostics: print(d['N'],f"{abs(d['A']-19/18):.3e}",f"{abs(d['c']-1):.3e}")
    print('Methods at N=4096 (calibrated radii from the W2 stress):')
    for r in rows[-4:]:print(r)
    print('Weight stability:');[print(x) for x in reg]
    print('Generic epigraph solver:');[print(x) for x in out['generic_solver']]
