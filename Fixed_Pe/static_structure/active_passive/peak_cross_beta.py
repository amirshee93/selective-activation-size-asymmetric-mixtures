#!/usr/bin/env python3
import os
import csv
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator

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

# Path to your cross peaks data
fname = 'data/static_structure_cross/cross_phi_beta_peaks.csv'
FIGURE_DIR = 'figures/static_structure_cross'


# Path to your cross peaks data
fname = 'data/static_structure_cross/cross_phi_beta_peaks.csv'

# 1) Load data per φ
phis_data = defaultdict(lambda: {
    'beta': [],
    'pAC': [], 'pAD': [], 'pBC': [], 'pBD': [],
    'qAC': [], 'qAD': [], 'qBC': [], 'qBD': [],
})
with open(fname, newline='') as f:
    reader = csv.DictReader(f)
    for row in reader:
        phi = float(row['phi'])
        d   = phis_data[phi]
        b   = float(row['beta'])
        d['beta'].append(b)
        for col in ('pAC','pAD','pBC','pBD','qAC','qAD','qBC','qBD'):
            d[col].append(float(row[col]))

# 2) Select φ values to plot
selected_phis = [0.66, 0.68, 0.70]
if selected_phis:
    phis = sorted(phi for phi in phis_data if phi in selected_phis)
else:
    phis = sorted(phis_data.keys())

# markers and colors
phi_markers = ['o', 's', '^', 'D', 'v', 'P', 'X']
phi_colors  = ['#6c1f21', '#446986', '#284d26', '#984ea3',
               '#ff7f00', '#ffff33', '#a65628']

# 3) species mapping
species = {
    'AC': ('pAC', 'qAC'),
    'AD': ('pAD', 'qAD'),
    'BC': ('pBC', 'qBC'),
    'BD': ('pBD', 'qBD'),
}

# 4) β-axis ticks and labels
beta_ticks      = np.arange(0.5, 2.01, 0.1)
label_positions = [0.5, 1.0, 2.0]
beta_labels     = [
    f"{x:.1f}" if any(np.isclose(x, pos, atol=1e-6) for pos in label_positions)
    else ""
    for x in beta_ticks
]

# 5) Create subplots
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

# 6) Top row: peak heights
for idx, (label, (pcol, _)) in enumerate(species.items()):
    ax = axes[0, idx]
    for i, phi in enumerate(phis):
        d = phis_data[phi]
        β, p = zip(*sorted(zip(d['beta'], d[pcol])))
        ax.plot(
            β, p,
            marker=phi_markers[i % len(phi_markers)],
            linestyle='-',
            markersize=6,
            color=phi_colors[i % len(phi_colors)],
            label=fr'${phi:.2f}$'
        )
    ax.grid(False)
    if idx == 0:
        ax.legend(
            loc='upper center',
            title=r'$\phi$',
            fontsize=fontsize - 8,
            title_fontsize=fontsize - 4,
            frameon=False,
            labelspacing=0.2,
            columnspacing=0.2,
            handletextpad=0.2
        )
        ax.set_ylabel(r'$S_{\mathrm{peak}}$', fontsize=fontsize)

# 7) Bottom row: peak positions → spacing = 2π/q
for idx, (label, (_, qcol)) in enumerate(species.items()):
    ax = axes[1, idx]
    for i, phi in enumerate(phis):
        d = phis_data[phi]
        β, q = zip(*sorted(zip(d['beta'], d[qcol])))
        spacing = [2.0 * np.pi / qi for qi in q]
        ax.plot(
            β, spacing,
            marker=phi_markers[i % len(phi_markers)],
            linestyle='-',
            markersize=6,
            color=phi_colors[i % len(phi_colors)]
        )
    ax.set_xscale('log')
    ax.set_xticks(beta_ticks)
    ax.set_xticklabels(
        [fr'${lbl}$' if lbl else "" for lbl in beta_labels],
        fontsize=fontsize
    )
    ax.xaxis.set_minor_locator(
        LogLocator(base=10, subs=np.arange(0.1, 1.0, 0.1), numticks=100)
    )
    ax.grid(False)
    if idx == 0:
        ax.set_ylabel(r'$2\pi/q_{\mathrm{peak}}$', fontsize=fontsize)
    ax.set_xlabel(r'$\beta$', fontsize=fontsize, labelpad=-3)

# 8) Titles & panel labels
titles = [
    r'$\mathrm{A-C}$',
    r'$\mathrm{A-D}$',
    r'$\mathrm{B-C}$',
    r'$\mathrm{B-D}$'
]
for j, title in enumerate(titles):
    axes[0, j].set_title(title, fontsize=fontsize)

panel_labels = list('abcdefgh')
for ax, lab in zip(axes.flat, panel_labels):
    ax.text(
        -0.15, 1.06,
        rf'$\mathbf{{{lab}}}$',
        transform=ax.transAxes,
        fontsize=fontsize,
        fontweight='bold'
    )

# 9) Save & show
os.makedirs(FIGURE_DIR, exist_ok=True)
fig.savefig(os.path.join(FIGURE_DIR, 'peak_cross.pdf'), dpi=600)
fig.savefig(os.path.join(FIGURE_DIR, 'peak_cross.png'), dpi=600)
plt.show()
