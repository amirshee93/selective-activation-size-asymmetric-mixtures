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
labelsize  = 16
plt.rcParams['xtick.labelsize'] = labelsize
plt.rcParams['ytick.labelsize'] = labelsize

# Path to your passive peaks data
fname = 'data/static_structure_passive/passive_phi_beta_peaks.csv'

# 1) Load data into a dict of lists for each φ
phis_data = defaultdict(lambda: defaultdict(list))
with open(fname, newline='') as f:
    reader = csv.DictReader(f)
    for row in reader:
        phi = float(row['phi'])
        d   = phis_data[phi]
        beta = float(row['beta'])
        d['beta'].append(beta)
        for col in ('peak_tot', 'peak_CC', 'peak_DD', 'peak_CD', 'q_tot', 'q_CC', 'q_DD', 'q_CD'):
            d[col].append(float(row[col]) if row.get(col) else np.nan)

# 2) Fixed β-values to plot
selected_betas = [0.5, 2.0]
beta_markers   = ['o', 's', '^']
beta_colors    = ['#6c1f21', '#446986', '#284d26']

# 3) Sort φ-values
phis = sorted(phis_data.keys())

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
    'Tot': ('peak_tot', 'q_tot'),
    'CC':  ('peak_CC',  'q_CC'),
    'DD':  ('peak_DD',  'q_DD'),
    'CD':  ('peak_CD',  'q_CD'),
}

# 6) Top row: peak heights vs φ
for idx, (label, (pcol, _)) in enumerate(species.items()):
    ax = axes[0, idx]
    for j, beta in enumerate(selected_betas):
        # extract p-values for this beta across φ
        p_vals = [
            phis_data[phi][pcol][phis_data[phi]['beta'].index(beta)]
            if beta in phis_data[phi]['beta'] else np.nan
            for phi in phis
        ]
        ax.plot(
            phis, p_vals,
            marker=beta_markers[j], linestyle='-', markersize=6,
            color=beta_colors[j], label=fr'${beta:.1f}$'
        )
    ax.grid(False)
    if idx == 0:
        ax.legend(
            loc='lower center', title=r'$\beta$',
            fontsize=fontsize-4, title_fontsize=fontsize-4,
            frameon=False, labelspacing=0.1, columnspacing=0.2
        )
        ax.set_ylabel(r'$S_{\mathrm{peak}}$', fontsize=fontsize)

# 7) Bottom row: spacing (2π/q_peak) vs φ
for idx, (label, (_, qcol)) in enumerate(species.items()):
    ax = axes[1, idx]
    for j, beta in enumerate(selected_betas):
        spacing = [
            2 * np.pi / phis_data[phi][qcol][phis_data[phi]['beta'].index(beta)]
            if beta in phis_data[phi]['beta'] and phis_data[phi][qcol][phis_data[phi]['beta'].index(beta)]
            else np.nan
            for phi in phis
        ]
        ax.plot(
            phis, spacing,
            marker=beta_markers[j], linestyle='-', markersize=6,
            color=beta_colors[j]
        )
    ax.grid(False)
    if idx == 0:
        ax.set_ylabel(r'$2\pi/q_{\mathrm{peak}}$', fontsize=fontsize)
    ax.set_xlabel(r'$\phi$', fontsize=fontsize)

# 8) Titles & panel labels
titles = [
    r'$\mathrm{Passive~Total}$',
    r'$\mathrm{Small~(C-C)}$',
    r'$\mathrm{Large~(D-D)}$',
    r'$\mathrm{C-D}$'
]
for j, title in enumerate(titles):
    axes[0, j].set_title(title, fontsize=fontsize)
panel_labels = list('abcdefgh')
for ax, lab in zip(axes.flat, panel_labels):
    ax.text(
        -0.15, 1.06, rf'$\mathbf{{{lab}}}$',
        transform=ax.transAxes, fontsize=fontsize, fontweight='bold'
    )

# 9) Save & show
fig.savefig('peak_passive_phi.pdf', dpi=600)
fig.savefig('peak_passive_phi.png', dpi=600)
plt.show()
