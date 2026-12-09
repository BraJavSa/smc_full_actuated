#!/usr/bin/env python3
"""Figures quoted in the results of Campaigns 2 and 3 (access.tex).

Campaign 2 (results/T*_data/traj_T*.csv): reaching phase, errors after 20 s, error spectrum, normal error against the
normal acceleration of the reference (delay signature), equivalent force M w and the share of it explained by the
velocity. Campaign 3 (results/dist_D*.csv): saturation, surface activity, rate of delta against L_i and k_2,i,
estimation deviation and decay rate once the surfaces return to zero."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter, welch

RES = Path(__file__).resolve().parent.parent / 'results'
M = np.array([25.65, 25.0, 2.11])
LAM = np.array([1.65, 1.50, 1.00])
K2 = np.array([0.11, 0.09, 0.15])
L = np.array([0.029, 0.024, 0.043])


def intervals(mask, t, min_len=0.3):
    idx = np.where(mask)[0]
    if not len(idx):
        return []
    br = np.where(np.diff(idx) > 3)[0]
    a = [idx[0]] + [idx[b + 1] for b in br]
    b = [idx[b] for b in br] + [idx[-1]]
    return [(round(t[i], 1), round(t[j], 1)) for i, j in zip(a, b) if t[j] - t[i] > min_len]


def campaign2():
    for k in ('T1', 'T2', 'T3'):
        d = pd.read_csv(RES / f'{k}_data' / f'traj_{k}.csv')
        t = d.t.values
        h = np.median(np.diff(t))
        m = t >= 20
        e = np.hypot(d.ex, d.ey).values
        pe = np.abs(d.epsi.values)
        mu = d[['mu1', 'mu2', 'mu3', 'mu4']].abs().max(axis=1).values
        S = d[['su', 'sv', 'sr']].abs().values
        band = np.percentile(S[m], 95, axis=0)
        inside = np.convolve(np.all(S <= band, axis=1), np.ones(30), 'same') >= 29
        above = np.where(e > 0.10)[0]
        t_off = t[above[above < np.searchsorted(t, 25)].max()]
        print(f'{k}: e0 {e[0]:.3f} m, |epsi0| {pe[0]:.3f} rad, e < 0.10 m at {t_off:.1f} s, surfaces in band at '
              f'{t[np.argmax(inside)]:.1f} s, saturated {(mu[t < 20] >= 0.995).sum() * h:.1f} s')
        print(f'   after 20 s: RMSE {100 * np.sqrt(np.mean(e[m] ** 2)):.2f} cm, heading RMSE '
              f'{np.sqrt(np.mean(pe[m] ** 2)):.3f} rad, |mu| max {mu[m].max():.2f}')
        rd = np.gradient(np.unwrap(d.psid.values), t)
        print(f'   max |r_d| {np.abs(rd).max():.3f} rad/s')
        f, P = welch(d.ex.values[m] - d.ex.values[m].mean(), fs=1 / h, nperseg=256)
        _, P2 = welch(d.ey.values[m] - d.ey.values[m].mean(), fs=1 / h, nperseg=256)
        cum = np.cumsum(P + P2) / np.sum(P + P2)
        print(f'   90% of the error power below {f[np.searchsorted(cum, 0.9)]:.2f} Hz')
        vx, vy = np.gradient(d.xd.values, t), np.gradient(d.yd.values, t)
        ax, ay = np.gradient(vx, t), np.gradient(vy, t)
        sp = np.hypot(vx, vy)
        nx, ny = -vy / sp, vx / sp
        en = d.ex.values * nx + d.ey.values * ny
        an = ax * nx + ay * ny
        c = np.dot(en[m], an[m]) / np.dot(an[m], an[m])
        print(f'   e_n = {c:.3f} a_n -> effective delay {-c * LAM[:2].mean():.2f} s, mean e_n {100 * en[m].mean():.1f} cm')
        W = d[['wu', 'wv', 'wr']].values * M
        nu = d[['u', 'v', 'r']].values
        for j, c in enumerate('uv'):
            X = np.c_[nu[:, j], nu[:, j] * np.abs(nu[:, j]), np.ones(len(t))][m]
            b, *_ = np.linalg.lstsq(X, W[m, j], rcond=None)
            r2 = 1 - np.var(W[m, j] - X @ b) / np.var(W[m, j])
            print(f'   M w_{c}: {np.sqrt(np.mean(W[m, j] ** 2)):.2f} N rms, R2 against velocity {r2:.2f}')


def campaign3():
    for D in ('D1', 'D2', 'D3'):
        d = pd.read_csv(RES / f'dist_{D}.csv')
        t = d.t.values
        h = np.median(np.diff(t))
        e = np.hypot(d.ex, d.ey).values
        mu = d[['mu1', 'mu2', 'mu3', 'mu4']].abs().max(axis=1).values
        sat = mu >= 0.995
        dl = d[['du', 'dv', 'dr']].values
        W = d[['wu', 'wv', 'wr']].values
        S = d[['su', 'sv', 'sr']].values
        dd = savgol_filter(dl, 31, 2, deriv=1, delta=h, axis=0)
        t_sat = t[sat].max()
        m = t > t_sat + 1
        print(f'{D}: saturation {intervals(sat, t)}')
        for i, c in enumerate('uv'):
            act = (np.abs(S[:, i]) > 2e-3) & m
            print(f'   s_{c} active {intervals(act, t)}, |d delta_{c}| > k2 {intervals((np.abs(dd[:, i]) > K2[i]) & m, t)}, '
                  f'max rate {np.abs(dd[m, i]).max():.3f}, in (L, k2) with s at zero '
                  f'{((~act) & m & (np.abs(dd[:, i]) > L[i]) & (np.abs(dd[:, i]) < K2[i])).sum() * h:.1f} s')
        conv = t[np.where(np.abs(S).max(axis=1) > 1e-3)[0][-1]]
        mc = t > conv + 1
        dev = np.abs(W + dl)[mc].max(axis=0)[:2] / np.abs(dl[mc]).max(axis=0)[:2]
        print(f'   surfaces at zero after {conv:.1f} s, |w + delta| / |delta| max {100 * dev.max():.1f} %, '
              f'peak error {e[t >= 20].max():.3f} m at {t[t >= 20][np.argmax(e[t >= 20])]:.1f} s, '
              f'heading max after 25 s {np.abs(d.epsi.values[t >= 25]).max():.1e} rad')
    d = pd.read_csv(RES / 'dist_D1.csv')
    t = d.t.values
    e = np.hypot(d.ex, d.ey).values
    for a, b in ((41.4, 42.6), (41.6, 43.0)):
        w = (t >= a) & (t <= b)
        print(f'D1 decay rate {-np.polyfit(t[w], np.log(e[w]), 1)[0]:.2f} 1/s in [{a}, {b}] s')


if __name__ == '__main__':
    campaign2()
    campaign3()
