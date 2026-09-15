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
    [0.50],   # panels a, d
    [0.96],   # panels b, e
    [2.00],   # panels c, f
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
dir_P_P = "../Fixed_Pe/shear_stress_pdfs/passive/data"
dir_A_P = "../Fixed_Pe/shear_stress_pdfs/active_passive/data"
dir_A_A = "../Fixed_Pe/shear_stress_pdfs/active/data"

# ---------------------------
# Series definitions & styling by interaction type
# ---------------------------
series_defs = [
    ("P–P", dir_P_P, "--", False, 1),
    ("A–P", dir_A_P, "-",  True,  1),
    ("A–A", dir_A_A, "-.", False, 2),
]

# color and marker mapping per series
color_map = {
    "P–P": "tab:blue",
    "A–P": "tab:red",
    "A–A": "tab:green",
}
marker_map = {
    "P–P": "s",
    "A–P": "o",
    "A–A": "^",
}

pdf_dirs    = [phi_ac, phi_bd]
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
        beta_val = betas[0]
        # --- Legend: interaction types only ---
        proxies, leg_labels = [], []
        label_map = {
            "P–P": "passive",
            "A–P": "mixed",
            "A–A": "active"
        }
        for name, _, ls, fill, mew in series_defs:
            proxies.append(Line2D([0], [0],
                                  color=color_map[name], linestyle=ls,
                                  marker=marker_map[name],
                                  markerfacecolor=color_map[name] if fill else 'none',
                                  markeredgecolor=color_map[name],
                                  markeredgewidth=mew,
                                  markersize=8))
            leg_labels.append(label_map[name])

        ax.legend(proxies, leg_labels,
                  loc='center left',
                  fontsize=fontsize-6,
                  bbox_to_anchor=(0, 0.4),
                  title_fontsize=labelsize,
                  frameon=False,
                  borderpad=0.2)


        # --- Plot data ---
        for name, data_dir, ls, fill, mew in series_defs:
            c = color_map[name]
            m = marker_map[name]
            for β in betas:
                pat = os.path.join(
                    data_dir,
                    f"phi_{phi_val:.2f}_size_{β:.2f}_sr_1.0e-06.csv"
                )
                for fn in sorted(glob.glob(pat)):
                    x, pdf = load_pdf_csv(fn)
                    ax.loglog(
                        x, pdf,
                        color=c,
                        linestyle=ls,
                        marker=m,
                        markevery=50,
                        markerfacecolor=c if fill else 'none',
                        markeredgecolor=c,
                        markeredgewidth=mew,
                        linewidth=1,
                        markersize=6,
                        alpha=0.8
                    )

        # --- Axes formatting ---
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(1e-5, 2e-3)
        ax.set_ylim(9e1, 1e4)
        ax.tick_params(labelsize=labelsize)
        ax.set_xlabel(r'$\sigma_{xy}$', fontsize=fontsize, labelpad=-2)
        ax.set_ylabel(r'$\mathrm{PDF}(\dot{\gamma}=10^{-6})$', fontsize=fontsize)

        # panel letter
        idx_flat = row*3 + col
        ax.text(-0.15, 1.035,
                rf'$\textbf{{{panel_labels[idx_flat]}}}$',
                transform=ax.transAxes,
                fontsize=fontsize, fontweight='bold')
        # φ‐value annotation
        ax.text(0.35, 0.92,
                rf'$\phi={phi_val},~\beta={beta_val:.2f}$',
                transform=ax.transAxes,
                fontsize=labelsize)
        
        ax.xaxis.set_minor_locator(LogLocator(base=10.0,
                                              subs=range(1, 10),
                                              numticks=12))
        ax.tick_params(axis='x', which='minor', direction='in', length=2)

# Save + show
fig.savefig('SI_fig3.pdf', dpi=300)
fig.savefig('SI_fig3.png', dpi=300)
plt.show()
