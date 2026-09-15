#!/usr/bin/env python3
import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator
from matplotlib.lines import Line2D

# ---------------------------
# Plot settings
# ---------------------------
plt.rcParams['text.usetex']     = True
plt.rcParams['font.family']     = 'Helvetica'
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
fontsize   = 20
labelsize  = 16
point_size = 50

# ---------------------------
# β‐values grouped for panels
# ---------------------------
beta_groups = [
    [0.50],  # panel a, d
    [0.96],  # panel b, e
    [2.00],  # panel c, f
]
phi_ac = 0.68   # first row
phi_bd = 0.69   # second row

# ---------------------------
# Load PDF helper
# ---------------------------
def load_pdf_csv(fn):
    data = np.genfromtxt(fn, delimiter=',', names=True)
    x, y = np.asarray(data['sigma_xy'], float), np.asarray(data['pdf'], float)
    m = np.isfinite(x) & np.isfinite(y) & (y > 0)
    x, y = x[m], y[m]
    if x.size and np.nanmin(x) < 0:
        xmax = float(np.nanmax(np.abs(x)))
        lo = max(xmax * 1e-4, 1e-8)
        s = np.logspace(np.log10(lo), np.log10(xmax), 2000)
        p = np.interp(s, x, y, left=0.0, right=0.0) + np.interp(-s, x, y, left=0.0, right=0.0)
        return s, p
    m = x > 0
    return x[m], y[m]

# ---------------------------
# Paths for PDF data
# ---------------------------
dir_A_P = "../Fixed_Pe/shear_stress_pdfs/active_passive/data"
dir_A_P_random = "../Fixed_Pe/shear_stress_pdfs/random_activation/data"

# ---------------------------
# Series definitions:
#   (label, path, linestyle, fill, markeredgewidth, color, marker)
# ---------------------------
series_defs = [
    ('selective~activation', dir_A_P,       '-', True,  1, 'crimson', 'D'),
    ('random~activation',    dir_A_P_random, '--', True,  1, 'black',   'o'),
]

pdf_dirs     = [phi_ac, phi_bd]
panel_labels = ['a','b','c','d','e','f']

# ---------------------------
# Build figure
# ---------------------------
fig, axes = plt.subplots(2, 3, figsize=(12, 8))
fig.subplots_adjust(left=0.075, right=0.975, bottom=0.08, top=0.95,
                    wspace=0.35, hspace=0.35)

for row in range(2):
    phi_val = pdf_dirs[row]
    for col in range(3):
        ax = axes[row, col]
        betas = beta_groups[col]

        # --- Legend proxies and labels ---
        proxies, labels = [], []
        for name, _, ls, fill, mew, color, marker in series_defs:
            proxies.append(Line2D([0], [0],
                                  color=color,
                                  linestyle=ls,
                                  marker=marker,
                                  markerfacecolor=color if fill else 'none',
                                  markeredgecolor=color,
                                  markeredgewidth=mew,
                                  markersize=8))
            labels.append(rf'$\textit{{{name}}}$')
        ax.legend(proxies, labels,
                  loc='upper left',
                  fontsize=fontsize-6,
                  title_fontsize=labelsize,
                  frameon=False,
                  borderpad=0.2)

        # --- Plot each series ---
        for name, data_dir, ls, fill, mew, color, marker in series_defs:
            for β in betas:
                pattern = os.path.join(
                    data_dir,
                    f"phi_{phi_val:.2f}_size_{β:.2f}_sr_1.0e-06.csv"
                )
                for fn in sorted(glob.glob(pattern)):
                    x, pdf = load_pdf_csv(fn)
                    ax.loglog(
                        x, pdf,
                        color=color,
                        linestyle=ls,
                        marker=marker,
                        markevery=50,
                        markerfacecolor=color if fill else 'none',
                        markeredgecolor=color,
                        markeredgewidth=mew,
                        linewidth=1,
                        markersize=6,
                        alpha=0.8
                    )

        # --- Axes formatting ---
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(1e-5, 2e-3)
        ax.set_ylim(8e1, 3e4)
        ax.tick_params(labelsize=labelsize)
        ax.set_xlabel(r'$\sigma_{xy}$', fontsize=fontsize, labelpad=-2)
        ax.set_ylabel(r'$\mathrm{PDF}(\dot{\gamma}=10^{-6})$', fontsize=fontsize)

        # panel letter
        idx = row * 3 + col
        ax.text(-0.15, 1.035,
                rf'$\textbf{{{panel_labels[idx]}}}$',
                transform=ax.transAxes,
                fontsize=fontsize, fontweight='bold')

        # annotation
        ax.text(0.10, 0.35, rf"$\phi={phi_val}$",
                transform=ax.transAxes, fontsize=fontsize-2)
        ax.text(0.10, 0.45, rf"$\beta={β:.2f}$",
                transform=ax.transAxes, fontsize=fontsize-2)

        ax.xaxis.set_minor_locator(LogLocator(base=10.0,
                                              subs=range(1, 10),
                                              numticks=12))
        ax.tick_params(axis='x', which='minor', direction='in', length=2)

# Save + show
fig.savefig('SI_fig5.pdf', dpi=300)
fig.savefig('SI_fig5.png', dpi=300)
plt.show()
