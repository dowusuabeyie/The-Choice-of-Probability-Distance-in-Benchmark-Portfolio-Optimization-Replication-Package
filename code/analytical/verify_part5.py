import os
"""Independent numerical checks for Section 4.
Not substitutes for the mathematical proofs.
Run: python verify_part5.py
"""
import math
import numpy as np
from scipy.optimize import linprog

rng = np.random.default_rng(20261109)
m0, M0 = 0.5, 1.5
alpha = (1-m0)/(M0-m0)

# Test exact adaptive-envelope rearrangement against a linear program.
for k in range(45):
    n=40
    h=rng.exponential(1.0, n)**2
    bounds=[(m0,M0)]*n
    res=linprog(-h, A_eq=np.ones((1,n)), b_eq=[n], bounds=bounds,method='highs')
    assert res.success, res.message
    lp=np.dot(res.x,h)/n
    expected=m0*np.mean(h)+(M0-m0)*np.mean(np.sort(h)[-n//2:])*alpha
    assert abs(lp-expected)<1e-9, (lp, expected)

# Analytic displacement h(u)=c^2u^2, and W2 optimizer.
from scipy.integrate import quad
integral=0.5 * (1/3) + (1-(1/2)**3)/3
assert abs(integral-11/24)<1e-13
assert abs(math.sqrt(3*integral)-math.sqrt(11/8))<1e-13

# Triangle inequality for the adaptive metric on sampled quantile curves.
n=400
u=(np.arange(n)+0.5)/n

def empirical_adaptive_norm(d):
    h=np.asarray(d)**2
    return np.sqrt(m0*np.mean(h)+(M0-m0)*np.sum(np.sort(h)[-int(alpha*n):])/n)

for _ in range(50):
    qs=[np.sort(rng.standard_normal(n)) for __ in range(3)]
    assert empirical_adaptive_norm(qs[0]-qs[2]) <= (empirical_adaptive_norm(qs[0]-qs[1])+empirical_adaptive_norm(qs[1]-qs[2])+1e-10)

# Check the constructive weighted-ball perturbation step of Theorem 4.16.
epsilon=0.1
w=1+0.2*u
v=1+0.23*u
m=min(w.min(),v.min())
eta=np.max(np.abs(w-v))
qB=0.3+u
q0=qB  # common, strictly feasible reference point
kappa=epsilon/2
for i in range(100):
    raw=rng.standard_normal(n)
    raw/=np.sqrt(np.mean(w*raw**2))
    x=qB+epsilon*raw
    assert np.mean(w*(x-qB)**2) <= epsilon**2+1e-12
    a=np.sqrt(1+eta/m)-1
    t=epsilon*a/(kappa+epsilon*a)
    y=(1-t)*x+t*q0
    assert np.sqrt(np.mean(v*(y-qB)**2)) <= epsilon +1e-10
    bound=t*(epsilon/np.sqrt(m)+np.sqrt(np.mean((q0-qB)**2)))
    assert np.sqrt(np.mean((x-y)**2))<=bound+1e-10

print('PASS: 45 envelope LP checks; exact coefficient 11/24; 50 metric triangle tests; 100 feasible-set interpolation checks.')
