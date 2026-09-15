#!/usr/bin/env python3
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
labelsize  = 16
plt.rcParams['xtick.labelsize'] = labelsize
plt.rcParams['ytick.labelsize'] = labelsize

# Path to your data file
fname = 'data/static_structure_active/active_phi_beta_peaks.csv'

# 1) Load data into a dict of lists for each φ
phis_data = defaultdict(lambda: {
    'beta': [], 'peak_tot': [], 'peak_AA': [], 'peak_BB': [], 'peak_AB': [],
    'q_tot': [],  'q_AA': [],    'q_BB': [],    'q_AB': [],
})
with open(fname, newline='') as f:
    reader = csv.DictReader(f)
    for row in reader:
        phi = float(row['phi'])
        d   = phis_data[phi]
        b   = float(row['beta'])
        d['beta'].append(b)
        for col in ('peak_tot','peak_AA','peak_BB','peak_AB',
                    'q_tot','q_AA','q_BB','q_AB'):
            d[col].append(float(row[col]))

# 2) Select φ-values between 0.62 and 0.72
phis = sorted(phi for phi in phis_data if 0.62 <= phi <= 0.72)

# 3) Mapping of labels to data columns
species = {
    'Total': ('peak_tot', 'q_tot'),
    'AA':    ('peak_AA',  'q_AA'),
    'BB':    ('peak_BB',  'q_BB'),
    'AB':    ('peak_AB',  'q_AB'),
}

# 4) Select β-values to plot
selected_betas = [0.5, 0.54, 0.96, 1.04, 1.86, 2.0]
beta_markers = ['o', 's', '^', 'D', 'v', 'P', 'X']
beta_colors  = ['#6c1f21', '#446986', '#284d26', '#984ea3',
               '#ff7f00', '#ffff33', '#a65628']

# 5) Create figure and subplots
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

# 6) Top row: peak heights vs φ
for idx, (label, (peak_col, _)) in enumerate(species.items()):
    ax = axes[0, idx]
    for j, beta in enumerate(selected_betas):
        p_vals = []
        for phi in phis:
            d = phis_data[phi]
            # find index of this β in the φ-entry
            idx_beta = next((i for i, b in enumerate(d['beta']) if np.isclose(b, beta)), None)
            if idx_beta is not None:
                p_vals.append(d[peak_col][idx_beta])
            else:
                p_vals.append(np.nan)
        m = beta_markers[j % len(beta_markers)]
        c = beta_colors[j % len(beta_colors)]
        ax.plot(phis, p_vals,
                marker=m,
                linestyle='-',
                markersize=6,
                color=c,
                label=fr'$\beta={beta:.1f}$')
    ax.grid(False)
    if idx == 0:
        ax.legend(loc='lower center',
                  title=r'$\beta$',
                  fontsize=fontsize-4,
                  title_fontsize=fontsize-4,
                  frameon=False,
                  labelspacing=0.1,
                  columnspacing=0.2)
        ax.set_ylabel(r'$S(q)^{\mathrm{peak}}$', fontsize=fontsize)

# 7) Bottom row: peak positions (2π/q_peak) vs φ
for idx, (label, (_, q_col)) in enumerate(species.items()):
    ax = axes[1, idx]
    for j, beta in enumerate(selected_betas):
        spacings = []
        for phi in phis:
            d = phis_data[phi]
            idx_beta = next((i for i, b in enumerate(d['beta']) if np.isclose(b, beta)), None)
            if idx_beta is not None:
                q_val = d[q_col][idx_beta]
                spacings.append(2.0 * np.pi / q_val)
            else:
                spacings.append(np.nan)
        m = beta_markers[j % len(beta_markers)]
        c = beta_colors[j % len(beta_colors)]
        ax.plot(phis, spacings,
                marker=m,
                linestyle='-',
                markersize=6,
                color=c,
                label=fr'$\beta={beta:.1f}$')
    ax.set_xlabel(r'$\phi$', fontsize=fontsize, labelpad=-3)
    ax.grid(False)
    if idx == 0:
        ax.set_ylabel(r'$2\pi/q_{\mathrm{peak}}$', fontsize=fontsize)

# 8) Titles and panel labels
axes[0, 0].set_title(r'$\mathrm{Total~Active}$', fontsize=fontsize)
axes[0, 1].set_title(r'$\mathrm{Small~(A-A)}$',    fontsize=fontsize)
axes[0, 2].set_title(r'$\mathrm{Large~(B-B)}$',    fontsize=fontsize)
axes[0, 3].set_title(r'$\mathrm{A-B}$',            fontsize=fontsize)

panel_labels = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']
for ax, lab in zip(axes.flat, panel_labels):
    ax.text(
        -0.15, 1.06,
        rf'$\textbf{{{lab}}}$',
        transform=ax.transAxes,
        fontsize=fontsize,
        fontweight='bold'
    )

# 9) Save and show
fig.savefig('peak_active_phi.pdf', dpi=600)
fig.savefig('peak_active_phi.png', dpi=600)
plt.show()
