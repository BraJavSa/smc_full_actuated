#!/usr/bin/env python3
"""Feasibility of the LMI of the stability analysis for one super-twisting loop.

xi = (|s|^(1/2) sgn(s), z),  A = [[-k1/2, 1/2], [-k2, 0]],  b = (0, 1),  C = (1, 0),  |rho| <= L |xi_1|.
Feasible if there are P = P^T > 0 and eps >= 0 with
    [[A^T P + P A + eps L^2 C^T C,  P b], [b^T P,  -eps]] < 0.
Solved as min over (P, eps) of the largest eigenvalue (normalized trace P = 1); feasible if the minimum is < 0.
"""
import numpy as np
from scipy.optimize import minimize


def margin(k1, k2, L):
    A = np.array([[-k1 / 2, 0.5], [-k2, 0.0]])
    b = np.array([[0.0], [1.0]])
    C = np.array([[1.0, 0.0]])

    def f(z):
        p11, p12, le = z
        p22 = 1.0 - p11
        P = np.array([[p11, p12], [p12, p22]])
        if np.linalg.eigvalsh(P).min() <= 1e-6:
            return 1e3
        eps = np.exp(le)
        Mx = np.block([[A.T @ P + P @ A + eps * L**2 * C.T @ C, P @ b], [b.T @ P, -eps * np.eye(1)]])
        return np.linalg.eigvalsh(Mx).max()

    best = min((minimize(f, z0, method='Nelder-Mead', options={'xatol': 1e-9, 'fatol': 1e-12, 'maxiter': 4000})
                for z0 in ([0.5, -0.1, 0.0], [0.8, -0.3, -2.0], [0.3, 0.1, 1.0], [0.9, -0.2, -4.0])),
               key=lambda r: r.fun)
    return best.fun


if __name__ == '__main__':
    import sys
    k1, k2, L = map(float, sys.argv[1:4])
    print(margin(k1, k2, L))
