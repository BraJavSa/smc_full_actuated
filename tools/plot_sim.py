#!/usr/bin/env python3
"""Paper figures of the simulations (results/*.csv from tools/sta_sim.py), single column, style of paper_style.py.

  traj_paths.pdf     executed path of T1..T3 coloured by the position error, reference on top
  errors_box.pdf     box plots of the position error [mm, log scale] of the six runs, from the initial pose
  surfaces.pdf       sliding surfaces s_u, s_v, s_r of T2 during the first seconds
  states_T1.pdf      full width: pose and reference, error and sliding surface of each DOF in T1
  disturbance.pdf    full width: disturbance delta and its estimate -w per DOF (rows) under D1..D3 (columns)
Usage:  python3 tools/plot_sim.py          (from the smc_full_actuated root)
Output: paper_overleaf/images/<name>.pdf (+ .png in results/)
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

import paper_style as st
from sta_sim import AREA

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / 'results'
OUT = ROOT / 'paper_overleaf' / 'images'
COL = [st.BLUE, st.ORANGE, st.TEAL]
REF, REAL = st.INK, st.ORANGE              # used by the nominal-run figures (not in the paper any more)


def load(name):
    return np.genfromtxt(RES / f'{name}.csv', delimiter=',', names=True)


def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf')
    fig.savefig(RES / f'{name}.png', dpi=300)
    print(OUT / f'{name}.pdf')


CMAP = LinearSegmentedColormap.from_list('err', ['#1D4ED8', '#06B6D4', '#FACC15'])   # same scale as the flatness paper


def paths():
    """Executed path from the initial pose, coloured by the position error normalized by its maximum, reference on top."""
    fig, axes = plt.subplots(1, 3, figsize=(3.5, 2.15))
    for ax, T in zip(axes, ('T1', 'T2', 'T3')):
        d = load(f'traj_{T}')
        e = np.hypot(d['ex'], d['ey'])
        emax = float(e.max())                                # initial offset
        pts = np.c_[d['x'], d['y']].reshape(-1, 1, 2)
        lc = LineCollection(np.concatenate([pts[:-1], pts[1:]], axis=1), cmap=CMAP, norm=plt.Normalize(0, 1),
                            lw=2.2, capstyle='round', zorder=2)
        en = np.clip(e / emax, 0, 1)
        lc.set_array(0.5 * (en[:-1] + en[1:]))
        ax.add_collection(lc)
        ax.plot(d['xd'], d['yd'], color=REF, lw=0.6, ls=(0, (4, 3)), zorder=3)
        ax.add_patch(plt.Rectangle((-AREA[0] / 2, -AREA[1] / 2), AREA[0], AREA[1], fill=False, ec=st.LIMIT,
                                   lw=0.6, ls=(0, (1, 1.5)), zorder=1))
        ax.set_aspect('equal')
        L = 0.5 * max(AREA) + 0.15
        ax.set_xlim(-L, L); ax.set_ylim(-L, L)
        ax.set_xticks([-4, -2, 0, 2, 4]); ax.set_yticks([-4, -2, 0, 2, 4])
        ax.set_title(rf'$T_{T[1]}$' + '\n' + rf'$e_{{\max}}={100 * emax:.0f}$ cm', fontsize=7.5, pad=2, linespacing=1.1)
        ax.set_xlabel(r'$x\ [\mathrm{m}]$', labelpad=1)
        st.grid(ax)
    axes[0].set_ylabel(r'$y\ [\mathrm{m}]$', labelpad=1)
    for ax in axes[1:]:
        ax.set_yticklabels([])
    fig.subplots_adjust(left=0.12, right=0.99, bottom=0.36, top=0.87, wspace=0.12)
    cax = fig.add_axes([0.3, 0.125, 0.45, 0.03])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap=CMAP), cax=cax, orientation='horizontal')
    cb.set_ticks([0, 0.5, 1]); cb.ax.tick_params(labelsize=7, length=2)
    cb.outline.set_linewidth(0.5)
    save(fig, 'traj_paths')


def errors():
    """Box plots of the position error of the six runs from the initial pose (initial offset included)."""
    runs = [('traj_T1', r'$T_1$'), ('traj_T2', r'$T_2$'), ('traj_T3', r'$T_3$'),
            ('dist_D1', r'$D_1$'), ('dist_D2', r'$D_2$'), ('dist_D3', r'$D_3$')]
    ep, eh = [], []
    for name, _ in runs:
        d = load(name)
        ss = d['t'] >= 0.0
        ep.append(1000 * np.hypot(d['ex'], d['ey'])[ss])
        eh.append(np.abs(d['epsi'])[ss])
    fig, ax0 = plt.subplots(1, 1, figsize=(3.5, 1.7))
    colors = [st.BLUE] * 3 + [st.ORANGE] * 3
    for ax, data, lab in ((ax0, ep, r'$\|(e_x,e_y)\|\ [\mathrm{mm}]$'),):
        bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=True,
                        medianprops=dict(color=st.INK, lw=0.9),
                        whiskerprops=dict(color=st.INK, lw=0.6), capprops=dict(color=st.INK, lw=0.6),
                        flierprops=dict(marker='o', ms=1.2, mfc=st.LIMIT, mec='none', alpha=0.6))
        for patch, c in zip(bp['boxes'], colors):
            patch.set_facecolor(c); patch.set_alpha(0.35); patch.set_edgecolor(c); patch.set_linewidth(0.8)
        ax.set_xticks(range(1, 7)); ax.set_xticklabels([r for _, r in runs])
        ax.set_ylabel(lab, labelpad=2)
        ax.set_yscale('log')
        ax.set_ylim(min(float(x.min()) for x in data), max(float(x.max()) for x in data))
        st.grid(ax, axis='y')
    fig.subplots_adjust(left=0.13, right=0.99, bottom=0.15, top=0.97)
    save(fig, 'errors_box')
    for (name, _), a, h in zip(runs, ep, eh):
        print(f'{name}: pos median {np.median(a):.3f} q3 {np.percentile(a, 75):.3f} max {a.max():.3f} mm | '
              f'psi median {np.median(h):.4f} q3 {np.percentile(h, 75):.4f} max {h.max():.4f} rad')


def surfaces(run='traj_T2', tmax=10.0):
    """Sliding surfaces of one run during the first tmax seconds (reaching phase), one row per DOF."""
    d = load(run)
    m = d['t'] <= tmax
    rows = (('su', r'$s_u\ [\mathrm{m/s}]$'), ('sv', r'$s_v\ [\mathrm{m/s}]$'), ('sr', r'$s_r\ [\mathrm{rad/s}]$'))
    fig, axes = plt.subplots(3, 1, figsize=(3.5, 2.4), sharex=True)
    for ax, (c, lab) in zip(axes, rows):
        ax.axhline(0, color=REF, lw=0.9, zorder=1)
        ax.plot(d['t'][m], d[c][m], color=REAL, lw=0.8, zorder=2)
        ax.set_ylabel(lab, labelpad=2)
        ax.set_xlim(0, tmax)
        st.grid(ax)
    axes[-1].set_xlabel(r'$\mathrm{Time}\ [\mathrm{s}]$', labelpad=1)
    fig.align_ylabels(axes)
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.14, top=0.98, hspace=0.18)
    save(fig, 'surfaces')


def states(run='traj_T1'):
    """Full-width figure, columns = DOF (x, y, psi): pose and reference, error and sliding surface."""
    d = load(run)
    tt = d['t']
    fig, axes = plt.subplots(3, 3, figsize=(7.16, 3.9), sharex=True)
    cols = (('x', 'xd', 'ex', 'su', r'$x\ [\mathrm{m}]$', r'$e_x\ [\mathrm{m}]$', r'$s_u\ [\mathrm{m/s}]$'),
            ('y', 'yd', 'ey', 'sv', r'$y\ [\mathrm{m}]$', r'$e_y\ [\mathrm{m}]$', r'$s_v\ [\mathrm{m/s}]$'),
            ('psi', 'psid', 'epsi', 'sr', r'$\psi\ [\mathrm{rad}]$', r'$e_\psi\ [\mathrm{rad}]$',
             r'$s_r\ [\mathrm{rad/s}]$'))
    for j, (q, qd, e, s, lq, le, ls) in enumerate(cols):
        ax = axes[0, j]
        ax.plot(tt, d[qd], color=REF, lw=1.1, zorder=2)
        ax.plot(tt, d[q], color=REAL, lw=0.8, ls='--', zorder=3)
        ax.set_ylabel(lq, labelpad=2)
        ax = axes[1, j]
        ax.axhline(0, color=REF, lw=0.9, zorder=1)
        ax.plot(tt, d[e], color=REAL, lw=0.8, zorder=2)
        ax.set_ylim(min(0.0, d[e].min()), max(0.0, d[e].max()))
        ax.set_ylabel(le, labelpad=2)
        ax = axes[2, j]
        ax.axhline(0, color=REF, lw=0.9, zorder=1)
        ax.plot(tt, d[s], color=REAL, lw=0.8, zorder=2)
        ax.set_ylim(min(0.0, d[s].min()), max(0.0, d[s].max()))
        ax.set_ylabel(ls, labelpad=2)
        for a in axes[:, j]:
            a.set_xlim(0, tt[-1])
            st.grid(a)
        axes[2, j].set_xlabel(r'$\mathrm{Time}\ [\mathrm{s}]$', labelpad=1)
    h = [Line2D([], [], color=REAL, lw=0.8, ls='--'), Line2D([], [], color=REF, lw=1.1)]
    fig.legend(h, ['PlaDyPos', 'Reference'], loc='lower center', ncol=2, bbox_to_anchor=(0.53, 0.0),
               handlelength=1.8, columnspacing=1.6)
    for a in axes.T:
        fig.align_ylabels(a)
    fig.subplots_adjust(left=0.07, right=0.975, bottom=0.17, top=0.98, hspace=0.15, wspace=0.32)
    save(fig, 'states_T1')


def disturbance():
    """Full-width figure, rows = DOF (u, v, r), columns = D1..D3: disturbance delta and its estimate -w."""
    fig, axes = plt.subplots(3, 3, figsize=(7.16, 3.6), sharex='col', sharey='row')
    rows = (('u', r'$\dot u\ [\mathrm{m/s^2}]$', 0.75), ('v', r'$\dot v\ [\mathrm{m/s^2}]$', 0.75),
            ('r', r'$\dot r\ [\mathrm{rad/s^2}]$', 0.65))
    for j, D in enumerate(('D1', 'D2', 'D3')):
        d = load(f'dist_{D}')
        axes[0, j].text(0.5, 1.03, rf'$T_{{{D[1]}d}}$', transform=axes[0, j].transAxes, ha='center', va='bottom')
        for i, (c, lab, lim) in enumerate(rows):
            ax = axes[i, j]
            ax.axhline(0, color=st.LIMIT, lw=0.4, zorder=1)
            ax.plot(d['t'], -d[f'w{c}'], **st.VEH_KW, zorder=2)
            ax.plot(d['t'], d[f'd{c}'], **st.REF_KW, zorder=3)
            full = 1.08 * max(max(np.abs(load(f'dist_{E}')[f'd{c}']).max(), np.abs(load(f'dist_{E}')[f'w{c}']).max())
                              for E in ('D1', 'D2', 'D3'))
            ax.set_ylim(-full, full); ax.set_xlim(0, d['t'][-1])          # full range, not clipped
            if j == 0:
                ax.set_ylabel(lab, labelpad=2)
            st.grid(ax)
    for ax in axes[-1]:
        ax.set_xlabel(r'$\mathrm{Time}\ [\mathrm{s}]$', labelpad=1)
    h = [Line2D([], [], **st.REF_KW), Line2D([], [], **st.VEH_KW)]
    fig.legend(h, [r'Disturbance $\delta$', r'Estimate $-w$'], loc='lower center', ncol=2,
               bbox_to_anchor=(0.53, 0.0), handlelength=2.6, columnspacing=1.8, frameon=False)
    fig.align_ylabels(axes[:, 0])
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.17, top=0.95, hspace=0.12, wspace=0.08)
    save(fig, 'disturbance')


def campaign3():
    """Full page width, one column per run T_kd: position error, heading error (log), sliding surfaces, and the
    disturbance delta with its estimate -w in u, v, r."""
    runs = ('D1', 'D2', 'D3')
    L = {D: load(f'dist_{D}') for D in runs}
    plt.rcParams.update({'xtick.labelsize': 5.5, 'ytick.labelsize': 5.5, 'axes.labelsize': 6.0, 'font.size': 6.0})
    fig, axes = plt.subplots(6, 3, figsize=(3.5, 5.4), sharex='col', sharey='row')
    emax = 2.0 * max(np.hypot(d['ex'], d['ey']).max() for d in L.values())
    pmax = 2.0 * max(np.abs(d['epsi']).max() for d in L.values())
    smax = 1.08 * max(np.abs(d[c]).max() for d in L.values() for c in ('su', 'sv', 'sr'))
    dmax = {c: 1.08 * max(max(np.abs(d[f'd{c}']).max(), np.abs(d[f'w{c}']).max()) for d in L.values()) for c in 'uvr'}
    for j, D in enumerate(runs):
        d = L[D]; t = d['t']
        axes[0, j].text(0.5, 1.04, rf'$T_{{{D[1]}d}}$', transform=axes[0, j].transAxes, ha='center', va='bottom')
        ax = axes[0, j]
        ax.semilogy(t, np.maximum(np.hypot(d['ex'], d['ey']), 1e-12), color=st.LIGHTBLUE, lw=0.9,
                    label=r'$\|(e_x,e_y)\|$')
        ax.set_ylim(1e-6, emax)
        ax = axes[1, j]
        ax.semilogy(t, np.maximum(np.abs(d['epsi']), 1e-12), color=st.RED, lw=0.9, label=r'$|e_\psi|$')
        ax.set_ylim(1e-7, pmax)
        ax = axes[2, j]
        ax.axhline(0, color=st.LIMIT, lw=0.5, zorder=1)
        for c, col, lab in zip(('su', 'sv', 'sr'), st.MU[:3], (r'$s_u$', r'$s_v$', r'$s_r$')):
            ax.plot(t, d[c], color=col, lw=0.8, zorder=2, label=lab)
        ax.set_ylim(-smax, smax)
        for i, c in enumerate('uvr'):
            ax = axes[3 + i, j]
            ax.axhline(0, color=st.LIMIT, lw=0.4, zorder=1)
            ax.plot(t, -d[f'w{c}'], **st.VEH_KW, zorder=2, label=r'$-w$')
            ax.plot(t, d[f'd{c}'], **st.REF_KW, zorder=3, label=r'$\delta$')
            ax.set_ylim(-dmax[c], dmax[c])
        for a in axes[:, j]:
            a.set_xlim(0, t[-1])
            st.grid(a)
        axes[-1, j].set_xlabel('Time [s]')
    labels = (r'$\|(e_x,e_y)\|$ [m]', r'$|e_\psi|$ [rad]', r'$s_i$',
              r'$\dot u$ [m/s$^2$]', r'$\dot v$ [m/s$^2$]', r'$\dot r$ [rad/s$^2$]')
    for i, lab in enumerate(labels):
        axes[i, 0].set_ylabel(lab)
    for i in (2, 3):
        h, l = axes[i, 0].get_legend_handles_labels()
        axes[i, 0].legend(h[::-1] if i == 3 else h, l[::-1] if i == 3 else l, loc='upper right', ncol=3,
                          handlelength=1.2, columnspacing=0.6, borderpad=0.2, handletextpad=0.3, fontsize=4.8)
    fig.align_ylabels(axes[:, 0])
    for a in axes.flat:
        for ln in a.get_lines():
            ln.set_linewidth(min(ln.get_linewidth(), 0.7))
        a.tick_params(length=2, pad=1)
    fig.subplots_adjust(left=0.135, right=0.97, top=0.965, bottom=0.065, hspace=0.16, wspace=0.12)
    save(fig, 'exp_campaign3')
    st.setup()


def dist_errors():
    """Full width, columns = D1..D3: position and heading errors (log scale) and the sliding surfaces."""
    fig, axes = plt.subplots(3, 3, figsize=(7.16, 3.7), sharex='col', sharey='row')
    elim = 2.0 * max(np.hypot(load(f'dist_{D}')['ex'], load(f'dist_{D}')['ey']).max() for D in ('D1', 'D2', 'D3'))
    plim = 2.0 * max(np.abs(load(f'dist_{D}')['epsi']).max() for D in ('D1', 'D2', 'D3'))
    slim = 1.08 * max(np.abs(load(f'dist_{D}')[c]).max() for D in ('D1', 'D2', 'D3') for c in ('su', 'sv', 'sr'))
    for j, D in enumerate(('D1', 'D2', 'D3')):
        d = load(f'dist_{D}')
        t = d['t']
        axes[0, j].text(0.5, 1.03, rf'$T_{{{D[1]}d}}$', transform=axes[0, j].transAxes, ha='center', va='bottom')
        ax = axes[0, j]
        ax.semilogy(t, np.maximum(np.hypot(d['ex'], d['ey']), 1e-12), color=st.LIGHTBLUE, lw=0.9)
        ax.set_ylim(1e-6, elim)
        ax = axes[1, j]
        ax.semilogy(t, np.maximum(np.abs(d['epsi']), 1e-12), color=st.RED, lw=0.9)
        ax.set_ylim(1e-7, plim)
        ax = axes[2, j]
        ax.axhline(0, color=st.LIMIT, lw=0.5, zorder=1)
        for c, col in zip(('su', 'sv', 'sr'), st.MU[:3]):
            ax.plot(t, d[c], color=col, lw=0.8, zorder=2)
        ax.set_ylim(-slim, slim)                 # full range of the surfaces, not clipped
        for a in axes[:, j]:
            a.set_xlim(0, t[-1])
            st.grid(a)
        axes[2, j].set_xlabel(r'Time [s]')
    axes[0, 0].set_ylabel(r'$\|(e_x,e_y)\|$ [m]')
    axes[1, 0].set_ylabel(r'$|e_\psi|$ [rad]')
    axes[2, 0].set_ylabel(r'$s_i$')
    h = [Line2D([], [], color=c, lw=0.9) for c in st.MU[:3]]
    fig.legend(h, [r'$s_u$ [m/s]', r'$s_v$ [m/s]', r'$s_r$ [rad/s]'], loc='lower center', ncol=3,
               bbox_to_anchor=(0.53, 0.0), frameon=False, handlelength=2.0, columnspacing=1.8)
    fig.align_ylabels(axes[:, 0])
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.16, top=0.95, hspace=0.12, wspace=0.08)
    save(fig, 'dist_errors')


if __name__ == '__main__':
    st.setup()
    disturbance(); dist_errors(); campaign3()          # campaign 3 (the nominal runs are no longer in the paper)
