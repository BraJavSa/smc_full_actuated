"""Measured vs model (one open-loop simulation of the whole record from the first measured velocity, driven by the
commands applied by the thrusters) for the identification and joystick runs of 2026-12-09.
Usage: python3 tools/plot_ident_runs.py   -> results/ident_runs.png / .pdf"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import paper_style as st

ROOT = Path(__file__).resolve().parent.parent
IDENT = ROOT.parent / 'pladypos' / 'model_identification'
sys.path.insert(0, str(IDENT))
from prep import prep                       # noqa: E402
from model import NAMES                     # noqa: E402
from validate import sim_record             # noqa: E402

RUNS = (('identification_20261209_025401', 'Identification'), ('joystick_20261209_030252', 'Joystick'))


def main():
    st.setup()
    m = json.load(open(IDENT / 'model.json'))
    th = np.array([m['parameters'][n] for n in NAMES]); c = m['thrust']
    rows = (('u', r'$u$ [m/s]'), ('v', r'$v$ [m/s]'), ('r', r'$r$ [rad/s]'))
    fig, axes = plt.subplots(4, 2, figsize=(7.16, 4.6), sharex='col',
                             gridspec_kw=dict(height_ratios=[1, 1, 1, 1.1], width_ratios=[3.4, 1.0]))
    for j, (name, title) in enumerate(RUNS):
        D = prep(IDENT / 'cache' / f'{name}.npz')
        t = D['t'] - D['t'][0]
        sim = sim_record(D, th, c=c)
        for i, (k, lab) in enumerate(rows):
            ax = axes[i, j]
            ax.plot(t, D['nu'][:, i], **st.REF_KW, label='Measured')
            ax.plot(t, sim[:, i], **st.VEH_KW, label='Model')
            e = np.sqrt(np.nanmean((sim[:, i] - D['nu'][:, i]) ** 2))
            print(f'{title} {k} RMSE {e:.3f}')
            if j == 0:
                ax.set_ylabel(lab)
        ax = axes[3, j]
        for q in range(4):
            ax.plot(t, D['mu'][:, q], color=st.MU[q], lw=0.6, label=rf'$\mu_{q + 1}$')
        ax.set_ylim(-1.05, 1.05)
        if j == 0:
            ax.set_ylabel(r'$\mu_i$')
        axes[0, j].text(0.5, 1.03, title, transform=axes[0, j].transAxes, ha='center', va='bottom')
        axes[3, j].set_xlabel('Time [s]')
        for a in axes[:, j]:
            a.set_xlim(0, t[-1]); st.grid(a)
    h1, l1 = axes[0, 0].get_legend_handles_labels(); h2, l2 = axes[3, 0].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=6, frameon=False, handlelength=2.4)
    fig.align_ylabels(axes[:, 0])
    fig.tight_layout(pad=0.3, h_pad=0.3, w_pad=0.6, rect=(0, 0.05, 1, 1))
    for ext in ('png', 'pdf'):
        fig.savefig(ROOT / 'results' / f'ident_runs.{ext}', dpi=200)


if __name__ == '__main__':
    main()
