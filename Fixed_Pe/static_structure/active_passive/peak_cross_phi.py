#!/usr/bin/env python3
import os
import csv
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------
# Plot settings
# ---------------------------
plt.rcParams['text.usetex']     = True
plt.rcParams['font.family']     = 'Helvetica'
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
fontsize   = 20
labelsize  = 16
plt.rcParams['xtick.labelsize'] = labelsize
plt.rcParams['ytick.labelsize'] = labelsize

# Paths
datapath   = 'data/static_structure_cross/cross_phi_beta_peaks.csv'
FIGURE_DIR = 'figures/static_structure_cross'
os.makedirs(FIGURE_DIR, exist_ok=True)

# 1) Load data per φ
phis_data = defaultdict(lambda: {
    'beta': [],
    'pAC': [], 'pAD': [], 'pBC': [], 'pBD': [],
    'qAC': [], 'qAD': [], 'qBC': [], 'qBD': [],
})
with open(datapath, newline='') as f:
    reader = csv.DictReader(f)
    for row in reader:
        phi = float(row['phi'])
        d   = phis_data[phi]
        b   = float(row['beta'])
        d['beta'].append(b)
        # read pAC, pAD, etc. directly
        for suffix in ('AC','AD','BC','BD'):
            d[f'p{suffix}'].append(float(row[f'p{suffix}']))
            d[f'q{suffix}'].append(float(row[f'q{suffix}']))

# 2) Sort φ-values
phis = sorted(phis_data.keys())

# 3) Fixed β-values to plot
selected_betas = [0.5, 1.0, 2.0]
beta_markers   = ['o', 's', '^']
beta_colors    = ['#6c1f21', '#446986', '#284d26']

# 4) Create figure and subplots
fig, axes = plt.subplots(
    2, 4,
    figsize=(12, 6),
    sharex='col',
    gridspec_kw={
        'left':   0.07,
        'right':  0.975,
        'bottom': 0.10,
        'top':    0.94,
        'wspace': 0.30,
        'hspace': 0.20
    }
)

# 5) Define species mapping
species = {
    'A-C': ('pAC', 'qAC'),
    'A-D': ('pAD', 'qAD'),
    'B-C': ('pBC', 'qBC'),
    'B-D': ('pBD', 'qBD'),
}

# 6) Top row: peak heights vs φ
for idx, (label, (pcol, _)) in enumerate(species.items()):
    ax = axes[0, idx]
    for j, beta in enumerate(selected_betas):
        p_vals = [
            phis_data[phi][pcol][phis_data[phi]['beta'].index(beta)]
            if beta in phis_data[phi]['beta'] else np.nan
            for phi in phis
        ]
        ax.plot(
            phis, p_vals,
            marker=beta_markers[j], linestyle='-', markersize=6,
            color=beta_colors[j], label=fr'$\beta={beta:.1f}$'
        )
    ax.grid(False)
    if idx == 0:
        ax.legend(
            loc='lower center', title=r'$\beta$',
            fontsize=fontsize-4, title_fontsize=fontsize-4,
            frameon=False, labelspacing=0.1, columnspacing=0.2
        )
        ax.set_ylabel(r'$S_{\mathrm{peak}}$', fontsize=fontsize)
    ax.set_title(rf'$\mathrm{{{label}}}$', fontsize=fontsize)

# 7) Bottom row: spacing (2π/q_peak) vs φ
for idx, (label, (_, qcol)) in enumerate(species.items()):
    ax = axes[1, idx]
    for j, beta in enumerate(selected_betas):
        spacings = []
        for phi in phis:
            if beta in phis_data[phi]['beta']:
                qval = phis_data[phi][qcol][phis_data[phi]['beta'].index(beta)]
                spacings.append(2*np.pi/qval if qval else np.nan)
            else:
                spacings.append(np.nan)
        ax.plot(
            phis, spacings,
            marker=beta_markers[j], linestyle='-', markersize=6,
            color=beta_colors[j]
        )
    ax.grid(False)
    if idx == 0:
        ax.set_ylabel(r'$2\pi/q_{\mathrm{peak}}$', fontsize=fontsize)
    ax.set_xlabel(r'$\phi$', fontsize=fontsize)

# 8) Panel labels
titles = ['A-C', 'A-D', 'B-C', 'B-D']
panel_labels = [chr(ord('a') + i) for i in range(8)]
for ax, lab in zip(axes.flat, panel_labels):
    ax.text(-0.15, 1.06, rf'$\mathbf{{{lab}}}$', transform=ax.transAxes,
            fontsize=fontsize, fontweight='bold')

# 9) Save and show
fig.savefig(os.path.join(FIGURE_DIR, 'peak_cross_phi.pdf'), dpi=600)
fig.savefig(os.path.join(FIGURE_DIR, 'peak_cross_phi.png'), dpi=600)
plt.show()
