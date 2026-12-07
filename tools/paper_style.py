"""Common style of the paper figures (IEEE single column, serif, Computer Modern math)."""
import matplotlib.pyplot as plt

INK = '#1F2937'          # text and reference lines
MUTED = '#6B7280'        # secondary text
GRID = '#E5E7EB'
BLUE = '#2563EB'         # simulation / our method
ORANGE = '#EA580C'       # real experiment
TEAL = '#0D9488'         # ideal simulation
LIMIT = '#9CA3AF'        # thrust limits


def setup():
    plt.rcParams.update({
        'font.size': 8.5, 'axes.labelsize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5,
        'font.family': 'serif', 'mathtext.fontset': 'cm', 'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'axes.edgecolor': INK, 'axes.linewidth': 0.6, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'lines.solid_capstyle': 'round',
    })


def grid(ax, axis='both'):
    ax.grid(True, axis=axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(pad=1.5)
