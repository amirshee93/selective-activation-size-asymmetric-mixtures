#!/usr/bin/env python3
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
lDelSize   = 16
plt.rcParams['xtick.labelsize'] = lDelSize
plt.rcParams['ytick.labelsize'] = lDelSize

# Path to grouped peaks data
fname = 'data/static_structure_grouped/grouped_phi_beta_peaks.csv'

# 1) Load and filter data for φ ∈ [0.62,0.72] and β ∈ {0.5, 2.0}
betas = [0.5, 2.0]
data = defaultdict(lambda: {})
phis_set = set()
with open(fname, newline='') as f:
    reader = csv.DictReader(f)
    for row in reader:
        phi = float(row['phi'])
        beta = float(row['beta'])
        if beta not in betas or phi < 0.62 or phi > 0.72:
            continue
        phis_set.add(phi)
        data[(phi, beta)] = {
            'peak_TT': float(row['peak_TT']), 'q_TT': float(row['q_TT']),
            'peak_AA': float(row['peak_AA']), 'q_AA': float(row['q_AA']),
            'peak_PP': float(row['peak_PP']), 'q_PP': float(row['q_PP']),
            'peak_AP': float(row['peak_AP']), 'q_AP': float(row['q_AP']),
        }
phis = sorted(phis_set)

# 2) Species mapping
species = {
    r'$\mathrm{Total}$': ('peak_TT', 'q_TT'),
    r'$\mathrm{A-A}$': ('peak_AA', 'q_AA'),
    r'$\mathrm{P-P}$': ('peak_PP', 'q_PP'),
    r'$\mathrm{A-P}$': ('peak_AP', 'q_AP'),
}

# 3) Styles for β curves
beta_markers = {0.5: 'o', 2.0: 's'}
beta_colors  = {0.5: "#0a2131", 2.0: "#57300d"}

fig, axes = plt.subplots(2, 4, figsize=(12, 6), sharex='col',
                         gridspec_kw={'left':0.07, 'right':0.975, 'bottom':0.10, 'top':0.94,
                                      'wspace':0.3, 'hspace':0.2})


# 5) Top row: S_peak vs φ for each species
for idx, (label, (pcol, _)) in enumerate(species.items()):
    ax = axes[0, idx]
    for beta in betas:
        y = [data[(phi, beta)][pcol] for phi in phis]
        ax.plot(phis, y,
                marker=beta_markers[beta], linestyle='-', markersize=6,
                color=beta_colors[beta], label=rf'$\beta={beta}$')
    ax.set_xlim(0.62, 0.72)
    ax.set_title(label, fontsize=fontsize)
    if idx == 0:
        ax.set_ylabel(r'$S_{\mathrm{peak}}$', fontsize=fontsize)
        ax.legend(loc='center left', fontsize=fontsize-6, frameon=False)
    ax.grid(False)

# 6) Bottom row: 2π/q_peak vs φ
for idx, (label, (_, qcol)) in enumerate(species.items()):
    ax = axes[1, idx]
    for beta in betas:
        q = [data[(phi, beta)][qcol] for phi in phis]
        spacing = [2 * np.pi / qi for qi in q]
        ax.plot(phis, spacing,
                marker=beta_markers[beta], linestyle='-', markersize=6,
                color=beta_colors[beta])
    ax.set_xlim(0.62, 0.72)
    if idx == 0:
        ax.set_ylabel(r'$2\pi/q_{\mathrm{peak}}$', fontsize=fontsize)
    ax.set_xlabel(r'$\phi$', fontsize=fontsize)
    ax.grid(False)

# 7) Panel labels (a-h)
panel_labels = list('abcdefgh')
for ax, lab in zip(axes.flatten(), panel_labels):
    ax.text(
        -0.15, 1.05,
        rf'$\textbf{{{lab}}}$',
        transform=ax.transAxes,
        fontsize=fontsize,
        fontweight='bold'
    )


# 7) Save & show
fig.savefig('peak_grouped_vs_phi.pdf', dpi=600)
fig.savefig('peak_grouped_vs_phi.png', dpi=600)
plt.show()
