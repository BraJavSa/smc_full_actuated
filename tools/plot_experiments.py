#!/usr/bin/env python3
"""Paper figures of the identification and the pool experiments (no titles: they go in the captions).

  python3 tools/plot_experiments.py          (from the smc_full_actuated root)

Inputs: results/T<k>_data/traj_T<k>.csv (experimental_tools, STA runs) and
pladypos/model_identification/validation_best60.csv (identify.py).
Outputs (paper_overleaf/images):
  validation.pdf     measured and model velocities + the four thruster commands
  exp_paths.pdf      xy paths of the pool runs (real size, centred in the basin frame) with the camera area
  exp_states_T<k>.pdf  full width: pose, errors and sliding surfaces of each DOF
  exp_box.pdf        box plots of the position and heading errors of the pool runs
The numbers of the error table are printed (and written to results/exp_metrics.json).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

import paper_style as st

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'paper_overleaf' / 'images'
IDENT = ROOT.parent / 'pladypos' / 'model_identification'
RUNS = [k for k in ('T1', 'T2', 'T3') if (ROOT / 'results' / f'{k}_data' / f'traj_{k}.csv').exists()]
T_EVAL = 20.0                       # errors evaluated after the initial offset is removed [s]
PHI = (0.071, 0.071, 0.09)          # boundary layer of tanh(s / phi) (experiments.yaml, sta_options)
CAMERA = (9.70, 9.19)               # area observed by the camera [m]
COLW, PAGEW = 3.5, 7.16             # IEEE column and page width [in]


def load(k):
    return np.genfromtxt(ROOT / 'results' / f'{k}_data' / f'traj_{k}.csv', delimiter=',', names=True)


def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf')
    fig.savefig(ROOT / 'results' / f'{name}.png', dpi=300)


def metrics(d):
    m = d['t'] > T_EVAL
    ep = np.hypot(d['ex'], d['ey'])[m]
    eps = np.degrees(np.abs(d['epsi'][m]))
    return dict(rmse_pos_cm=100 * np.sqrt((ep ** 2).mean()), mean_pos_cm=100 * ep.mean(), max_pos_cm=100 * ep.max(),
                rmse_psi_deg=np.sqrt((eps ** 2).mean()), max_psi_deg=eps.max(),
                rms_s=[float(np.sqrt((d[c][m] ** 2).mean())) for c in ('su', 'sv', 'sr')],
                duration_s=float(d['t'][-1]))


def fig_validation():
    """Best one-minute open-loop window of the joystick run: measured (on top) vs model, and thruster commands."""
    d = np.genfromtxt(IDENT / 'joystick_best60_ekf.csv', delimiter=',', names=True)
    t = d['t'] - d['t'][0]
    MEAS, MODEL = '#000000', st.LIGHTBLUE                    # measured: black dotted on top; model: blue underneath
    MUV = st.MU
    rows = (('u', r'$u$ [m/s]'), ('v', r'$v$ [m/s]'), ('r', r'$r$ [rad/s]'))
    fig, axes = plt.subplots(4, 1, figsize=(COLW, 4.1), sharex=True, gridspec_kw=dict(height_ratios=[1, 1, 1, 1.15]))
    for ax, (c, lab) in zip(axes, rows):
        ax.plot(t, d[c + '_sim'], color=MODEL, lw=1.3, alpha=1.0, solid_capstyle='round', label='Model', zorder=2)
        ax.plot(t, d[c], color=MEAS, lw=0.9, ls=(0, (1, 1.3)), label='Measured', zorder=3)
        ax.axhline(0, color=st.LIMIT, lw=0.4, zorder=1)
        ax.set_ylabel(lab)
    ax = axes[3]
    for i, c in enumerate(('mu_RF', 'mu_LF', 'mu_RB', 'mu_LB')):
        ax.plot(t, d[c], color=MUV[i], lw=0.7, label=rf'$\mu_{i + 1}$')
    ax.set_ylabel(r'$\mu_i$')
    ax.set_ylim(-1.2, 1.2)
    ax.set_yticks([-1, 0, 1])
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.30), ncol=4, frameon=False, handlelength=1.6,
              columnspacing=1.4)
    h, l = axes[0].get_legend_handles_labels()
    axes[0].legend(h[::-1], l[::-1], loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
                   handlelength=2.6, borderaxespad=0.1)
    for a in axes:
        a.set_xlim(0, t[-1])
        st.grid(a)
    axes[-1].set_xlabel(r'Time [s]')
    fig.align_ylabels(axes)
    fig.tight_layout(pad=0.3, h_pad=0.35)
    save(fig, 'validation')
    for c in 'uvr':
        print('validation window rmse', c, np.sqrt(((d[c + '_sim'] - d[c]) ** 2).mean()))


def fig_campaign2(D):
    """Full page width, one column per run: path (top) and, below, position error, heading error, sliding surfaces
    and applied control actions."""
    ks = list(D)
    plt.rcParams.update({'xtick.labelsize': 5.5, 'ytick.labelsize': 5.5, 'axes.labelsize': 6.0, 'font.size': 6.0})
    fig = plt.figure(figsize=(COLW, 4.9))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 3.3], hspace=0.17)
    gtop = outer[0].subgridspec(1, len(ks), wspace=0.14)
    gbot = outer[1].subgridspec(4, len(ks), hspace=0.16, wspace=0.14)
    L = 1.12 * max(max(np.abs(d['xd']).max(), np.abs(d['yd']).max()) for d in D.values())
    c3 = st.MU[:3]
    rows = (((('ex', r'$e_x$'), ('ey', r'$e_y$')), r'$e_x,\ e_y$ [m]'),
            ((('epsi', r'$e_\psi$'),), r'$e_\psi$ [rad]'),
            ((('su', r'$s_u$'), ('sv', r'$s_v$'), ('sr', r'$s_r$')), r'$s_i$'),
            ((('Tu', r'$\tau_u$'), ('Tv', r'$\tau_v$'), ('Tr', r'$\tau_r$')), r'$\tau_i$'))
    lims = []
    for series, _ in rows:
        lo = min(min(D[k][c].min() for c, _ in series) for k in ks); hi = max(max(D[k][c].max() for c, _ in series) for k in ks)
        pad = 0.06 * (hi - lo); lims.append((lo - pad, hi + pad))
    top = None
    for j, k in enumerate(ks):
        d = D[k]; t = d['t']
        ax = fig.add_subplot(gtop[0, j], sharey=top) if top is not None else fig.add_subplot(gtop[0, j])
        top = top or ax
        ax.plot(d['xd'], d['yd'], **st.REF_KW, label=r'$\eta_{d}$', zorder=3)
        ax.plot(d['x'], d['y'], **st.VEH_KW, label=r'$\eta$', zorder=2)
        ax.plot(d['x'][0], d['y'][0], 'o', color=st.LIGHTBLUE, mec='white', mew=0.4, ms=2.5, zorder=4)
        ax.set_xlim(-L, L); ax.set_ylim(-L, L); ax.set_aspect('equal', adjustable='box')
        ax.set_xticks([-3, 0, 3]); ax.set_yticks([-3, 0, 3])
        ax.set_xlabel(r'$x$ [m]', labelpad=1)
        if j == 0:
            ax.set_ylabel(r'$y$ [m]')
            ax.legend(loc='lower left', handlelength=1.6, borderpad=0.2, handletextpad=0.3, fontsize=4.8)
        else:
            ax.tick_params(labelleft=False)
        ax.text(0.5, 1.03, f'$T_{k[1]}$', transform=ax.transAxes, ha='center', va='bottom')
        st.grid(ax)
        prev = None
        for i, (series, lab) in enumerate(rows):
            a = fig.add_subplot(gbot[i, j], sharex=prev)
            prev = a
            a.axhline(0, color=st.LIMIT, lw=0.5, zorder=1)
            for (c, cl), col in zip(series, c3 if len(series) > 1 else (st.TEAL,)):
                a.plot(t, d[c], color=col, lw=0.8, label=cl, zorder=2)
            a.set_ylim(*lims[i]); a.set_xlim(0, t[-1])
            a.yaxis.set_major_locator(MaxNLocator(nbins=4))
            if j == 0:
                a.set_ylabel(lab)
                a.legend(loc='upper right', ncol=len(series), handlelength=1.2, columnspacing=0.6, borderpad=0.2,
                         handletextpad=0.3, fontsize=4.8)
            else:
                a.tick_params(labelleft=False)
            if i < len(rows) - 1:
                a.tick_params(labelbottom=False)
            else:
                a.set_xlabel('Time [s]')
            st.grid(a)
    for a in fig.axes:
        for ln in a.get_lines():
            ln.set_linewidth(min(ln.get_linewidth(), 0.7))
        a.tick_params(length=2, pad=1)
    fig.align_ylabels(fig.axes[:5])
    fig.subplots_adjust(left=0.13, right=0.97, top=0.965, bottom=0.07)
    save(fig, 'exp_campaign2')
    st.setup()


def fig_paths(D):
    fig, axes = plt.subplots(1, len(D), figsize=(COLW, 2.15), sharey=True)
    axes = np.atleast_1d(axes)
    L = 1.12 * max(max(np.abs(d['xd']).max(), np.abs(d['yd']).max()) for d in D.values())
    for ax, (k, d) in zip(axes, D.items()):
        ax.plot(d['x'], d['y'], **st.VEH_KW, label='PlaDyPos', zorder=2)
        ax.plot(d['xd'], d['yd'], **st.REF_KW, label='Reference', zorder=3)
        ax.plot(d['x'][0], d['y'][0], 'o', color=st.LIGHTBLUE, mec='white', mew=0.5, ms=4, zorder=4)
        ax.set_xlim(-L, L)
        ax.set_ylim(-L, L)
        ax.set_xticks([-3, 0, 3]); ax.set_yticks([-3, 0, 3])
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel(r'$x$ [m]')
        ax.text(0.5, 1.02, f'$T_{k[1]}$', transform=ax.transAxes, ha='center', va='bottom')
        st.grid(ax)
    axes[0].set_ylabel(r'$y$ [m]')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=2,
               frameon=False, handlelength=2.6)
    fig.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0.1, 1, 1))
    save(fig, 'exp_paths')


def scaled(ax, t, series, lim_mask, unit, label):
    """Plot the series scaled by 10^p so that the ticks are integers; the factor goes in the axis label."""
    peak = max(np.abs(y[lim_mask]).max() for y, _, _ in series)
    p = int(np.floor(np.log10(peak)))
    if peak / 10.0 ** p < 3.0:                    # keep a few integer ticks
        p -= 1
    f = 10.0 ** p
    for y, col, lab in series:
        ax.plot(t, y / f, color=col, lw=0.8, label=lab)
    lo = min(y[lim_mask].min() for y, _, _ in series) / f
    hi = max(y[lim_mask].max() for y, _, _ in series) / f
    pad = 0.08 * (hi - lo)
    ax.set_ylim(lo - pad, hi + 3 * pad)           # room for the legend at the top
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.axhline(0, color=st.LIMIT, lw=0.5, zorder=0)
    fac = '' if p == 0 else rf'$\times10^{{{p}}}$ '
    ax.set_ylabel(f'{label} [{fac}{unit}]')


def fig_states(k, d):
    """Layout of the live plotter: position error, heading error, sliding surfaces, applied control actions."""
    t = d['t']
    m = np.ones_like(t, dtype=bool)          # full range: from the initial offset
    c3 = st.MU[:3]
    fig, axes = plt.subplots(2, 2, figsize=(PAGEW, 3.4), sharex=True)
    (a_pos, a_psi), (a_s, a_tau) = axes
    scaled(a_pos, t, [(d['ex'], c3[0], r'$e_x$'), (d['ey'], c3[1], r'$e_y$')], m, 'm', r'$e_x,\ e_y$')
    scaled(a_psi, t, [(d['epsi'], c3[2], r'$e_\psi$')], m, 'rad', r'$e_\psi$')
    scaled(a_s, t, [(d['su'], c3[0], r'$s_u$'), (d['sv'], c3[1], r'$s_v$'), (d['sr'], c3[2], r'$s_r$')], m,
           'm/s, rad/s', r'$s_u,\ s_v,\ s_r$')
    scaled(a_tau, t, [(d['Tu'], c3[0], r'$\tau_u$'), (d['Tv'], c3[1], r'$\tau_v$'), (d['Tr'], c3[2], r'$\tau_r$')],
           m, r'N, N$\cdot$m', r'$\tau_u,\ \tau_v,\ \tau_r$')
    for a in axes.flat:
        a.set_xlim(0, t[-1])
        st.grid(a)
        a.legend(loc='upper right', ncol=3, fontsize=6.5, frameon=True, framealpha=1.0,
                 handlelength=1.4, columnspacing=1.0, borderpad=0.25)
    for a in axes[1]:
        a.set_xlabel('Time [s]')
    fig.align_ylabels(axes[:, 0]); fig.align_ylabels(axes[:, 1])
    fig.tight_layout(pad=0.3, h_pad=0.4, w_pad=1.5)
    save(fig, f'exp_states_{k}')


def fig_box(D):
    fig, axes = plt.subplots(1, 2, figsize=(COLW, 1.75))
    ks = list(D)
    data = [[100 * np.hypot(d['ex'], d['ey'])[d['t'] > T_EVAL] for d in D.values()],
            [np.degrees(np.abs(d['epsi']))[d['t'] > T_EVAL] for d in D.values()]]
    for ax, dd, lab in zip(axes, data, (r'$\|(e_x,e_y)\|$ [cm]', r'$|e_\psi|$ [deg]')):
        bp = ax.boxplot(dd, widths=0.5, patch_artist=True, showfliers=True,
                        medianprops=dict(color=st.INK, lw=0.9), whiskerprops=dict(color=st.INK, lw=0.6),
                        capprops=dict(color=st.INK, lw=0.6),
                        flierprops=dict(marker='o', ms=1.3, mfc=st.LIMIT, mec='none', alpha=0.7))
        for p, c in zip(bp['boxes'], st.RUNC):
            p.set_facecolor(c); p.set_alpha(0.55); p.set_edgecolor(c); p.set_linewidth(0.9)
        ax.set_xticks(range(1, len(ks) + 1)); ax.set_xticklabels([f'$T_{k[1]}$' for k in ks])
        ax.set_ylabel(lab)
        ax.set_ylim(bottom=0)
        st.grid(ax, axis='y')
    fig.tight_layout(pad=0.3, w_pad=1.2)
    save(fig, 'exp_box')


def main():
    st.setup()
    fig_validation()
    D = {k: load(k) for k in RUNS}
    fig_paths(D)
    fig_campaign2(D)
    for k, d in D.items():
        fig_states(k, d)
    fig_box(D)
    M = {k: metrics(d) for k, d in D.items()}
    (ROOT / 'results' / 'exp_metrics.json').write_text(json.dumps(M, indent=1))
    for k, v in M.items():
        print(k, {a: (np.round(b, 4).tolist() if isinstance(b, list) else round(b, 3)) for a, b in v.items()})


if __name__ == '__main__':
    main()
