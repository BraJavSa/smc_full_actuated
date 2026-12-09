"""Common style of the paper figures (IEEE, serif, Computer Modern math, full box, dashed light grid)."""
import matplotlib.pyplot as plt

INK = '#111111'          # text, medians
MUTED = '#6B7280'        # secondary text
LIMIT = '#A0A7B4'        # zero lines, limits, outliers
ORANGE = '#E8710A'       # PlaDyPos / model / estimate
LIGHTBLUE = '#3D9BE0'    # second series, boundary layer
TEAL = '#0D9488'
BLUE = LIGHTBLUE
AREA_FC = '#F3F6FA'      # camera area
MU = ('#3D9BE0', '#E8710A', '#2BA57A', '#8E6BBF')      # thruster commands
RUNC = ('#E8710A', '#3D9BE0', '#2BA57A')               # T1, T2, T3 / D-runs
REF_KW = dict(color='#111111', lw=0.85, ls=(0, (6, 4.5)))   # reference / measured: black, widely spaced dashes
VEH_KW = dict(color=ORANGE, lw=1.3)                         # vehicle / model


def setup():
    """Aesthetic of min-jerk-flatness-planning/comparison: serif with Computer Modern math, full box, dashed grid."""
    plt.rcParams.update({
        'font.size': 8.0, 'axes.labelsize': 8.0, 'xtick.labelsize': 7.0, 'ytick.labelsize': 7.0, 'legend.fontsize': 6.5,
        'font.family': 'serif', 'mathtext.fontset': 'cm', 'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'axes.edgecolor': 'black', 'axes.linewidth': 0.7, 'axes.labelcolor': 'black', 'xtick.color': 'black',
        'ytick.color': 'black', 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5,
        'ytick.major.size': 2.5, 'legend.frameon': True, 'legend.edgecolor': '#B8C2D1', 'legend.fancybox': False,
        'legend.framealpha': 1.0, 'lines.solid_capstyle': 'round',
    })


def grid(ax, axis='both'):
    ax.grid(True, axis=axis, linestyle='--', color='#CCCCCC', lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(pad=1.5)
