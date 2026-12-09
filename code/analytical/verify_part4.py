import os
"""Independent numerical check of the exact Part IV example.
Run: python verify_part4.py
The manuscript's results are analytical; these integrations are cross-checks.
"""
import math
import numpy as np

u = np.linspace(1e-8, 1 - 1e-8, 400001)
eps = 1 / 24
qB = u
xi = 9 / 8 - u / 4
gamma = 2 * u
budget = 7 / 12


def integral(y):
    return np.trapezoid(y, u)

for p in (2, 3):
    pprime = p / (p - 1)
    q = qB + eps * (pprime + 1) ** (1 / p) * u ** (1 / (p - 1))
    dist = integral(abs(q - qB) ** p) ** (1 / p)
    cost = integral(xi * q)
    risk = -integral(gamma * q)
    risk_formula = -2 / 3 - 2 * eps / (pprime + 1) ** (1 / pprime)
    print(f"W_{p}: distance={dist:.8f}; price={cost:.8f} < budget={budget:.8f}; risk={risk:.8f}; analytical risk={risk_formula:.8f}")
    assert abs(dist - eps) < 1e-6
    assert cost < budget
    assert abs(risk - risk_formula) < 1e-6

w = 1 + u
normalizer = math.sqrt(4 * math.log(2) - 2)
q = qB + eps * (2 * u / (1 + u)) / normalizer
w_dist = math.sqrt(integral(w * (q - qB) ** 2))
price = integral(xi * q)
print(f"weighted W_2: distance={w_dist:.8f}; price={price:.8f} < budget={budget:.8f}")
assert abs(w_dist - eps) < 1e-6
assert price < budget
print("All Part IV integration checks passed.")
