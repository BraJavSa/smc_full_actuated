#!/usr/bin/env python3
"""Simulation of the super-twisting SMC of the paper on the identified PlaDyPos model.

Controller (paper, Section "Super-Twisting Sliding Mode Control"):
  e = eta_d - eta (heading wrapped),  eps = J^T e,  nu_d = J^T deta_d + Lambda eps,  s = nu - nu_d
  gamma = dnu_d - K1 |s|^(1/2) sgn(s) + w,   dw = -K2 sgn(s),   tau = M gamma + C(nu) nu + D(nu) nu
  f = B^+ tau,  mu_i = sqrt(f/k+) or -sqrt(-f/k-),  saturated to [-1, 1] (thrust in [-k-, k+]).
Plant: identified 3-DOF Fossen model (config model_params.json) with damping -20 %, RK4 with 10 substeps, control at
30 Hz, ideal state measurement (no noise).
External disturbance: horizontal force in the inertial frame (constant, sine or sawtooth), rotated to the body.

Runs (results/<name>.csv):
  traj_T1, traj_T2, traj_T3        trajectory tracking without disturbance
  dist_D1, dist_D2, dist_D3        T_kd of the paper: trajectory T_k under disturbance D_k
Usage:  python3 tools/sta_sim.py          (from the smc_full_actuated root)
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / 'results'
P = json.load(open(ROOT / 'model_params.json'))['parameters']
TH = np.array([P[k] for k in ('m11', 'm22', 'm33', 'Xu', 'Xuu', 'Yv', 'Yvv', 'Nr', 'Nrr')])
KP, KN = 11.0596, 8.4389                       # thrust gains k+, k- [N] (model_params.json, identification of 2026-12-09)
THR = [(0.325, -0.325, 45.0), (0.325, 0.325, -45.0), (-0.325, -0.325, 135.0), (-0.325, 0.325, -135.0)]
B = np.array([[np.cos(np.radians(a)), np.sin(np.radians(a)), x * np.sin(np.radians(a)) - y * np.cos(np.radians(a))]
              for x, y, a in THR]).T
BP = B.T @ np.linalg.inv(B @ B.T)
H = 1.0 / 30.0                                # control period [s]

# controller gains
# gains of the pool experiments (experimental_tools/config/experiments.yaml, sta_options); the simulation uses the
# pure super-twisting law (sgn, no boundary layer, filter or anti-windup)
LAM = np.diag([1.65, 1.50, 1.00])             # surface gains Lambda [1/s]
K1 = np.diag([0.30, 0.26, 0.45])              # super-twisting gains, k2 > 3L + 2L^2/k1^2 for L_RATE
K2 = np.diag([0.11, 0.09, 0.15])               # surge/sway x1.5 for the faster T1/T2 (2026-12-09)
L_RATE = np.array([0.029, 0.024, 0.043])      # rate bounds L_i [m/s^3, m/s^3, rad/s^3], strict margin with K1, K2

def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def J(psi):
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def Smat(r):
    return np.array([[0.0, -r, 0.0], [r, 0.0, 0.0], [0.0, 0.0, 0.0]])


def Nvec(nu, th=TH):
    """C(nu) nu + D(nu) nu."""
    u, v, r = nu
    m1, m2, m3, xu, xuu, yv, yvv, nr, nrr = th
    return np.array([-m2 * v * r + (xu + xuu * abs(u)) * u,
                     m1 * u * r + (yv + yvv * abs(v)) * v,
                     (m2 - m1) * u * v + (nr + nrr * abs(r)) * r])


M = np.diag(TH[:3])

# plant with model mismatch: damping -20 % with respect to the identified parameters
TH_PLANT = TH * np.array([1.0, 1.0, 1.0, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8])
M_PLANT = np.diag(TH_PLANT[:3])


def thrust(mu):
    mu = np.clip(mu, -1.0, 1.0)
    return np.where(mu >= 0, KP, KN) * mu * np.abs(mu)


def command(f):
    return np.clip(np.where(f >= 0, np.sqrt(np.maximum(f, 0) / KP), -np.sqrt(np.maximum(-f, 0) / KN)), -1, 1)


# ---------------------------------------------------------------- references (analytic, up to second derivative)
# trajectories of the pool experiments (experiments.yaml t1..t3, centred): semi-axes of the workspace of 2026-12-08
AREA = (8.726, 8.270)                         # workspace (90 % of the area observed by the camera) [m]
AX, AY = 3.1227, 3.1246                       # semi-axes [m]


PERIOD = {'T1': 45.0, 'T2': 85.0, 'T3': 120.0}  # one lap [s] (experiments.yaml; T1, T2 were 85, 115 until 2026-12-09)


def trajectory(name, t):
    """eta_d, deta_d, ddeta_d of the trajectories of the methodology table."""
    if name == 'T1':                          # circle, heading oscillating slowly
        R, T = AY, PERIOD['T1']
        w = 2 * np.pi / T
        x, dx, ddx = R * np.cos(w * t), -R * w * np.sin(w * t), -R * w**2 * np.cos(w * t)
        y, dy, ddy = R * np.sin(w * t), R * w * np.cos(w * t), -R * w**2 * np.sin(w * t)
        Ap, wp = np.pi / 4, 2 * w                # heading: two oscillations per lap
        p, dp, ddp = Ap * np.sin(wp * t), Ap * wp * np.cos(wp * t), -Ap * wp**2 * np.sin(wp * t)
    elif name == 'T2':                        # figure eight, one slow heading turn per lap
        A, Bb, T = AX, AY, PERIOD['T2']
        w = 2 * np.pi / T
        x, dx, ddx = A * np.sin(w * t), A * w * np.cos(w * t), -A * w**2 * np.sin(w * t)
        y, dy, ddy = Bb * np.sin(2 * w * t), 2 * Bb * w * np.cos(2 * w * t), -4 * Bb * w**2 * np.sin(2 * w * t)
        p, dp, ddp = w * t, w, 0.0
    else:                                     # Lissajous 2:3, heading oscillating slowly
        A, Bb, T = AX, AY, PERIOD['T3']
        w = 2 * np.pi / T
        x, dx, ddx = A * np.sin(2 * w * t), 2 * A * w * np.cos(2 * w * t), -4 * A * w**2 * np.sin(2 * w * t)
        y, dy, ddy = Bb * np.sin(3 * w * t), 3 * Bb * w * np.cos(3 * w * t), -9 * Bb * w**2 * np.sin(3 * w * t)
        Ap = np.pi / 3
        p, dp, ddp = Ap * np.sin(w * t), Ap * w * np.cos(w * t), -Ap * w**2 * np.sin(w * t)
    return np.array([x, y, p]), np.array([dx, dy, dp]), np.array([ddx, ddy, ddp])


E0 = np.array([-0.4, 0.3, -0.35])            # initial pose offset [m, m, rad]
DURATION = PERIOD


# amplitudes [N]: largest forces that leave the thrusters margin to track T1-T3 (2026-12-09; 7, 7, 5 N before)
FD1, FD2, FD3 = 13.4, 17.0, 6.5


def disturbance(name, t):
    """Horizontal force in the inertial frame [N]."""
    if name == 'D1':                          # constant
        F, ang = FD1, np.radians(30.0)
    elif name == 'D2':                        # low-frequency sine
        F, ang = FD2 * np.sin(2 * np.pi * t / 40.0), np.radians(120.0)
    elif name == 'D3':                        # rotating direction (smooth, bounded rate; replaces the sawtooth)
        F, ang = FD3, np.radians(240.0) + 2 * np.pi * t / 60.0     # 7 N saturates the thrusters on T3
    else:
        return np.zeros(2)
    return F * np.array([np.cos(ang), np.sin(ang)])


# ---------------------------------------------------------------- simulation
def plant_rhs(x, f, Fd):
    eta, nu = x[:3], x[3:]
    tau = B @ f + J(eta[2]).T @ np.array([Fd[0], Fd[1], 0.0])
    return np.concatenate([J(eta[2]) @ nu, np.linalg.solve(M_PLANT, tau - Nvec(nu, TH_PLANT))])


def run(traj, dist=None):
    eta0, _, _ = trajectory(traj, 0.0)
    x = np.concatenate([eta0 + E0, np.zeros(3)])
    w = np.zeros(3)
    rows = []
    n = int(round(DURATION[traj] / H))
    for k in range(n + 1):
        t = k * H
        eta, nu = x[:3], x[3:]                # ideal measurement of the state
        etad, detad, ddetad = trajectory(traj, t)
        e = etad - eta
        e[2] = wrap(e[2])
        Jt = J(eta[2]).T
        S = Smat(nu[2])
        eps = Jt @ e
        nud = Jt @ detad + LAM @ eps
        s = nu - nud
        edot = detad - J(eta[2]) @ nu
        epsdot = Jt @ edot - S @ eps
        dnud = Jt @ ddetad - S @ Jt @ detad + LAM @ epsdot
        gamma = dnud - K1 @ (np.sqrt(np.abs(s)) * np.sign(s)) + w
        tau = M @ gamma + Nvec(nu)
        f0 = BP @ tau                             # minimum norm, shifted along the null space of B into the range
        lo, hi = -KN - f0.min(), KP - f0.max()
        if lo <= hi:
            f0 = f0 + min(max(0.0, lo), hi)
        mu = command(f0)
        f = thrust(mu)
        Fd = disturbance(dist, t)
        # disturbance acceleration of the model M dnu + N(nu) = tau + M delta, with tau the commanded force:
        # external force, model mismatch and the part of tau that the thrusters cannot deliver (saturation)
        nu_t = x[3:]
        acc = np.linalg.solve(M_PLANT, B @ f + J(x[2]).T @ np.array([Fd[0], Fd[1], 0.0]) - Nvec(nu_t, TH_PLANT))
        delta = acc - np.linalg.solve(M, tau - Nvec(nu_t))
        et = etad - x[:3]
        et[2] = wrap(et[2])
        rows.append([t, *x, *etad, *et, *s, *w, *delta, *(B @ f), *mu])
        w = w - K2 @ np.sign(s) * H
        if k == n:
            break
        hs = H / 10
        for _ in range(10):                   # RK4, zero-order hold of the thrusts and the disturbance
            k1 = plant_rhs(x, f, Fd)
            k2_ = plant_rhs(x + 0.5 * hs * k1, f, Fd)
            k3 = plant_rhs(x + 0.5 * hs * k2_, f, Fd)
            k4 = plant_rhs(x + hs * k3, f, Fd)
            x = x + hs / 6 * (k1 + 2 * k2_ + 2 * k3 + k4)
    return np.array(rows)


HEADER = ('t,x,y,psi,u,v,r,xd,yd,psid,ex,ey,epsi,su,sv,sr,wu,wv,wr,du,dv,dr,Tu,Tv,Tr,mu1,mu2,mu3,mu4')


def main():
    RES.mkdir(exist_ok=True)
    runs = [(f'traj_{T}', T, None) for T in ('T1', 'T2', 'T3')] + [(f'dist_D{k}', f'T{k}', f'D{k}') for k in (1, 2, 3)]   # T_kd: T_k under D_k
    for name, T, D in runs:
        d = run(T, D)
        np.savetxt(RES / f'{name}.csv', d, delimiter=',', header=HEADER, comments='', fmt='%.6g')
        ep = np.hypot(d[:, 10], d[:, 11])
        ss = d[:, 0] > 20.0
        print(f'{name}: position RMSE {100 * np.sqrt(np.mean(ep[ss] ** 2)):.2f} cm, max {100 * ep[ss].max():.2f} cm, '
              f'heading RMSE {np.degrees(np.sqrt(np.mean(d[ss, 12] ** 2))):.2f} deg, '
              f'|mu| max {np.abs(d[:, 25:29]).max():.2f}')


if __name__ == '__main__':
    main()
