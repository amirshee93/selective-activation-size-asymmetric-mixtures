"""Shared style reproducing the Nov19 main-text figures (generate_all.py: usetex CM, FS=20, LS=16, 12-in wide)."""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
FS, LS, AS = 20, 16, 14          # axis labels, ticks/legend, in-panel annotations
plt.rcParams.update({
    "text.usetex": False, "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": LS, "axes.labelsize": FS, "xtick.labelsize": LS, "ytick.labelsize": LS,
    "legend.fontsize": LS, "legend.title_fontsize": LS, "legend.frameon": False,
    "legend.borderpad": 0.1, "legend.labelspacing": 0.15, "legend.handletextpad": 0.2, "legend.columnspacing": 0.6,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "axes.spines.top": True, "axes.spines.right": True,
    "xtick.major.size": 4, "ytick.major.size": 4, "xtick.minor.size": 2, "ytick.minor.size": 2,
    "pdf.fonttype": 42, "savefig.dpi": 600, "axes.linewidth": 0.8, "lines.linewidth": 1.5, "lines.markersize": 7,
})
C_LA, C_SA, INK, MUTE, C_PAS = "darkred", "darkblue", "black", "0.40", "0.55"
C_RAND = "purple"
SHADE_LA, SHADE_SA = "#f2d7d5", "#d6e0f0"

def letter(ax, s, dx=-0.15, dy=1.02, fig=None):
    """Bold lowercase panel letter at top-left outside the axes (as label() in generate_all.py)."""
    ax.text(dx, dy, rf"$\mathbf{{{s}}}$", transform=ax.transAxes, fontsize=FS, va="bottom", ha="left")

def fletter(fig, x, y, s):
    fig.text(x, y, rf"$\mathbf{{{s}}}$", fontsize=FS, va="bottom", ha="left")

def logminor(ax, which="both"):
    for a in ([ax.xaxis, ax.yaxis] if which == "both" else [getattr(ax, which + "axis")]):
        a.set_minor_locator(mpl.ticker.LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=20))
        a.set_minor_formatter(mpl.ticker.NullFormatter())

def ticks(ax):
    ax.tick_params(axis="both", which="both", direction="in", top=True, right=True, labelsize=LS)
