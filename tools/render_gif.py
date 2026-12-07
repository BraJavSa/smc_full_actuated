#!/usr/bin/env python3
"""Animated GIF (1280 x 720 px) of each simulation of tools/sta_sim.py, in the style of the paper figures.

Left : reference path and pose, executed path, PlaDyPos drawn as its round hull and four thrusters (X configuration)
       with arrows proportional to the thrust, external force (scenarios D1..D3).
Right: (1) position error, (2) heading error (both as 1 s moving RMS, linear scale), (3) thruster forces f_i with their limits.
Usage:  python3 tools/render_gif.py [names...]        (default: all runs; from the smc_full_actuated root)
Output: results/gifs/<name>.gif
"""
import io
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Polygon
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style as st
import sta_sim

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / 'results'
OUT = RES / 'gifs'
RUNS = {'traj_T1': None, 'traj_T2': None, 'traj_T3': None, 'dist_D1': 'D1', 'dist_D2': 'D2', 'dist_D3': 'D3'}
C_TH = [st.BLUE, st.ORANGE, st.TEAL, '#9333EA']          # thrusters 1..4 (fixed order, as in the paper)
C_FORCE = '#BE123C'
C_REF = '#16A34A'                                         # reference pose (green arrow)
TH_POS = [(x, y) for x, y, _ in sta_sim.THR]
TH_ANG = [a for _, _, a in sta_sim.THR]
STEP = 1.0                                                # simulated seconds per frame


def setup_style():
    st.setup()
    plt.rcParams.update({'font.size': 11.0, 'axes.labelsize': 11.0, 'xtick.labelsize': 9.5, 'ytick.labelsize': 9.5,
                         'legend.fontsize': 9.5})


def render(name):
    d = np.genfromtxt(RES / f'{name}.csv', delimiter=',', names=True)
    dist = RUNS[name]
    t, x, y, psi = d['t'], d['x'], d['y'], d['psi']
    ep = 100 * np.hypot(d['ex'], d['ey'])
    eh = np.abs(d['epsi'])
    MU = np.vstack([d[f'mu{k + 1}'] for k in range(4)])
    F = sta_sim.thrust(MU.T).T
    TMAX = t[-1]
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    gs = fig.add_gridspec(3, 2, width_ratios=[1.0, 1.15], left=0.06, right=0.985, top=0.97, bottom=0.08,
                          wspace=0.17, hspace=0.22)
    axm = fig.add_subplot(gs[:, 0]); axe = fig.add_subplot(gs[0, 1]); axh = fig.add_subplot(gs[1, 1])
    axu = fig.add_subplot(gs[2, 1])

    def time_axis(ax, i, last=False):
        ax.axvline(t[i], color=st.LIMIT, lw=0.8)
        ax.set_xlim(0, TMAX)
        if last:
            ax.set_xlabel(r'$\mathrm{Time}\ [\mathrm{s}]$')
        else:
            ax.tick_params(labelbottom=False)
        st.grid(ax)

    def frame(tt):
        i = min(np.searchsorted(t, tt), len(t) - 1)
        for a in (axm, axe, axh, axu):
            a.cla()
        # ---------------- map
        axm.plot(d['xd'], d['yd'], color=st.INK, lw=1.0, ls=(0, (4, 3)), zorder=1)
        axm.plot(x[:i + 1], y[:i + 1], color=st.BLUE, lw=1.6, zorder=2)
        c_, s_ = np.cos(psi[i]), np.sin(psi[i]); R = np.array([[c_, -s_], [s_, c_]]); ctr = np.array([x[i], y[i]])
        for (bx, by), ang, col, fk in zip(TH_POS, TH_ANG, C_TH, F[:, i]):
            p = ctr + R @ np.array([bx, by])
            axm.plot([ctr[0], p[0]], [ctr[1], p[1]], color=st.INK, lw=2.0, zorder=4, solid_capstyle='round')
            axm.add_patch(Circle(p, 0.07, fc=col, ec=st.INK, lw=0.8, zorder=5))
            if abs(fk) > 0.2:
                dv = R @ np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))]) * fk * 0.06
                axm.add_patch(FancyArrowPatch(p, p + dv, arrowstyle='-|>', mutation_scale=9, color=col, lw=1.5,
                                              zorder=6))
        axm.add_patch(Circle(ctr, 0.2, fc='white', ec=st.INK, lw=1.2, zorder=5))
        bow = np.array([[0.33, 0.0], [0.17, 0.09], [0.17, -0.09]])          # bow marker (front of the hull)
        axm.add_patch(Polygon(ctr + bow @ R.T, closed=True, fc=st.INK, ec=st.INK, lw=0.6, zorder=6))
        # reference pose, moving in time
        cd, sd = np.cos(d['psid'][i]), np.sin(d['psid'][i]); pd_ = np.array([d['xd'][i], d['yd'][i]])
        axm.add_patch(FancyArrowPatch(pd_, pd_ + 0.6 * np.array([cd, sd]), arrowstyle='-|>', mutation_scale=16,
                                      color=C_REF, lw=2.4, zorder=9))
        axm.add_patch(Circle(pd_, 0.05, fc=C_REF, ec='white', lw=0.6, zorder=9))
        if dist is not None:
            Fd = sta_sim.disturbance(dist, t[i]); fm = float(np.hypot(*Fd)); base = np.array([-2.3, -2.55])
            if fm > 0.05:
                fdv = Fd / fm * 0.25 * fm
                axm.add_patch(FancyArrowPatch(base - fdv / 2 + [0.3, 0.0], base + fdv / 2 + [0.3, 0.0],
                                              arrowstyle='-|>', mutation_scale=16, color=C_FORCE, lw=2.2, zorder=8))
            axm.text(base[0] + 1.0, base[1], rf'$F_{{\mathrm{{ext}}}}={fm:.1f}\,\mathrm{{N}}$', color=C_FORCE,
                     va='center', fontsize=11)
        axm.add_patch(plt.Rectangle((-sta_sim.AREA[0] / 2, -sta_sim.AREA[1] / 2), sta_sim.AREA[0], sta_sim.AREA[1],
                                    fill=False, ec=st.LIMIT, lw=1.0, ls=(0, (1, 2)), zorder=0))
        axm.set_xlim(-2.75, 2.75); axm.set_ylim(-2.75, 2.75); axm.set_aspect('equal')
        axm.set_xlabel(r'$x\ [\mathrm{m}]$'); axm.set_ylabel(r'$y\ [\mathrm{m}]$')
        h = [Line2D([], [], color=st.INK, lw=1.0, ls=(0, (4, 3))), Line2D([], [], color=C_REF, lw=0, marker=r'$\rightarrow$', ms=16),
             Line2D([], [], color=st.BLUE, lw=1.6)]
        axm.legend(h, ['Path', 'Reference', 'PlaDyPos'], loc='upper right', ncol=3, frameon=True,
                   edgecolor=st.LIMIT, fancybox=False, framealpha=1.0)
        st.grid(axm)
        # ---------------- errors
        axe.plot(t[:i + 1], ep[:i + 1], color=st.BLUE, lw=1.1)
        axe.set_ylim(ep.min(), ep.max())
        axe.set_ylabel(r'$\|(e_x,e_y)\|\ [\mathrm{cm}]$')
        axe.text(0.99, 0.92, rf'${ep[i]:.2f}\ \mathrm{{cm}}$', transform=axe.transAxes, ha='right', va='top',
                 color=st.INK)
        time_axis(axe, i)
        axh.plot(t[:i + 1], eh[:i + 1], color=st.ORANGE, lw=1.1)
        axh.set_ylim(0, eh.max())
        axh.set_ylabel(r'$|e_\psi|\ [\mathrm{rad}]$')
        axh.text(0.99, 0.92, rf'${eh[i]:.3f}\ \mathrm{{rad}}$', transform=axh.transAxes, ha='right', va='top',
                 color=st.INK)
        time_axis(axh, i)
        # ---------------- thruster forces
        axu.axhline(0, color=st.LIMIT, lw=0.5)
        for lim in (sta_sim.KP, -sta_sim.KN):
            axu.axhline(lim, color=st.LIMIT, ls=':', lw=1.0)
        for k in range(4):
            axu.plot(t[:i + 1], F[k, :i + 1], color=C_TH[k], lw=0.7, label=rf'$f_{k + 1}$')
        axu.plot([], [], color=st.LIMIT, ls=':', lw=1.0, label='Limits')
        axu.set_ylim(-sta_sim.KN - 1.5, sta_sim.KP + 3.5); axu.set_ylabel(r'$\mathrm{Thrust}\ [\mathrm{N}]$')
        leg = axu.legend(loc='upper right', ncol=5, frameon=True, edgecolor=st.LIMIT, fancybox=False,
                         framealpha=1.0, handlelength=1.5)
        for h in leg.get_lines()[:4]:
            h.set_linewidth(2.0)
        time_axis(axu, i, last=True)
        fig.align_ylabels([axe, axh, axu])
        buf = io.BytesIO(); fig.savefig(buf, format='png', dpi=100); buf.seek(0)
        return Image.open(buf).convert('RGB')

    ts = list(np.arange(0.0, TMAX, STEP)) + [TMAX]
    imgs = [frame(tt) for tt in ts]
    plt.close(fig)
    # one global palette for all frames (no flicker), with pure white background
    sample = imgs[::max(1, len(imgs) // 24)] + [imgs[-1]]
    mosaic = Image.new('RGB', (imgs[0].width, imgs[0].height * len(sample)))
    for q, im in enumerate(sample):
        mosaic.paste(im, (0, q * imgs[0].height))
    pv = mosaic.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).getpalette()[:768]
    iw = max(range(256), key=lambda q: sum(pv[3 * q:3 * q + 3])); pv[3 * iw:3 * iw + 3] = [255, 255, 255]
    PAL = np.array(pv, dtype=np.int32).reshape(-1, 3)

    def to_global(im):
        a = np.asarray(im, dtype=np.int32); code = (a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]
        uniq, inv = np.unique(code.ravel(), return_inverse=True)
        rgb = np.stack([(uniq >> 16) & 255, (uniq >> 8) & 255, uniq & 255], axis=1)
        near = np.argmin(((rgb[:, None, :] - PAL[None, :, :]) ** 2).sum(axis=2), axis=1).astype(np.uint8)
        out = Image.fromarray(near[inv].reshape(code.shape), mode='P'); out.putpalette(pv)
        return out

    pal = [to_global(im) for im in imgs]
    dur = [70] * len(pal); dur[-1] = 2500
    OUT.mkdir(parents=True, exist_ok=True)
    pal[0].save(OUT / f'{name}.gif', save_all=True, append_images=pal[1:], duration=dur, loop=0, optimize=True)
    print(OUT / f'{name}.gif', len(pal), 'frames')
    return imgs[len(imgs) // 3]


if __name__ == '__main__':
    setup_style()
    names = sys.argv[1:] or list(RUNS)
    for n in names:
        render(n)
