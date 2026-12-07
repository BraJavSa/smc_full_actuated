"""Paper figure of the model validation: measured surge, sway and yaw velocities of PlaDyPos and one open-loop
simulation of the identified model over the best one-minute window of the validation experiment
(pladypos/model_identification/validation_best60.csv, written by identify.py). Style of paper_style.py."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import paper_style as st

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT.parent / 'pladypos' / 'model_identification' / 'validation_best60.csv'
OUT = ROOT / 'paper_overleaf' / 'images'


def main():
    st.setup()
    d = np.genfromtxt(CSV, delimiter=',', names=True)
    rows = (('u', r'$u\ [\mathrm{m/s}]$'), ('v', r'$v\ [\mathrm{m/s}]$'), ('r', r'$r\ [\mathrm{rad/s}]$'))
    fig, axes = plt.subplots(3, 1, figsize=(3.5, 2.6), sharex=True)
    for ax, (c, lab) in zip(axes, rows):
        ax.axhline(0, color=st.LIMIT, lw=0.4, zorder=1)
        ax.plot(d['t'], d[c], color=st.ORANGE, lw=0.8, zorder=2, label='Measured')
        ax.plot(d['t'], d[c + '_sim'], color=st.BLUE, lw=0.8, zorder=3, label='Model')
        ax.set_ylabel(lab, labelpad=2)
        ax.set_xlim(0, d['t'][-1])
        st.grid(ax)
    axes[0].legend(ncol=2, loc='lower right', bbox_to_anchor=(1.0, 0.97), borderaxespad=0, handlelength=1.6)
    axes[-1].set_xlabel(r'$\mathrm{Time}\ [\mathrm{s}]$', labelpad=1)
    fig.align_ylabels(axes)
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.13, top=0.94, hspace=0.18)
    fig.savefig(OUT / 'validation.pdf')
    fig.savefig(ROOT / 'results' / 'validation.png', dpi=300)
    print(OUT / 'validation.pdf')


if __name__ == '__main__':
    main()
