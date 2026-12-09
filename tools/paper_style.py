"""Common style of the paper figures (IEEE, serif, Computer Modern math, full box, dashed light grid)."""
import matplotlib.pyplot as plt

INK = '#111111'          # text, medians
MUTED = '#6B7280'        # secondary text
LIMIT = '#A0A7B4'        # zero lines, limits, outliers
RED = '#D7262E'          # PlaDyPos / model / estimate (style of the reference figure, 2026-12-09)
ORANGE = RED             # old name
LIGHTBLUE = '#3A7FC4'    # second series
TEAL = '#2BA84A'          # third series (green)
BLUE = LIGHTBLUE
AREA_FC = '#F3F6FA'      # camera area
MU = (LIGHTBLUE, RED, TEAL, '#8E44AD')                 # blue, red, green, purple
RUNC = (LIGHTBLUE, RED, TEAL)                          # T1, T2, T3 / D-runs
REF_KW = dict(color='#000000', lw=1.3, ls=(0, (4, 2.2)))     # reference / measured: black dashes
VEH_KW = dict(color=LIGHTBLUE, lw=1.1)                       # vehicle / model (main color: blue)


def setup():
    """Aesthetic of min-jerk-flatness-planning/comparison: serif with Computer Modern math, full box, dashed grid."""
    plt.rcParams.update({
        'font.size': 8.0, 'axes.labelsize': 8.0, 'xtick.labelsize': 7.0, 'ytick.labelsize': 7.0, 'legend.fontsize': 6.5,
        'font.family': 'serif', 'mathtext.fontset': 'cm', 'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'axes.edgecolor': 'black', 'axes.linewidth': 0.7, 'axes.labelcolor': 'black', 'xtick.color': 'black',
        'ytick.color': 'black', 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5,
        'ytick.major.size': 2.5, 'legend.frameon': True, 'legend.edgecolor': '#000000', 'legend.fancybox': False,
        'legend.framealpha': 1.0, 'patch.linewidth': 0.5, 'lines.solid_capstyle': 'round',
    })


def grid(ax, axis='both'):
    """Dotted major and minor grid (style of the reference figure)."""
    if ax.get_xscale() == 'linear' and ax.get_yscale() == 'linear':
        ax.minorticks_on()
    ax.grid(True, axis=axis, which='major', linestyle=':', color='#9A9A9A', lw=0.55)
    ax.grid(True, axis=axis, which='minor', linestyle=':', color='#D0D0D0', lw=0.4)
    ax.tick_params(which='minor', length=1.5, width=0.4)
    ax.set_axisbelow(True)
    ax.tick_params(pad=1.5)
