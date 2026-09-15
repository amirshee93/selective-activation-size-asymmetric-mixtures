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
point_size = 50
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

# 2) Select which φ‐values to plot (leave empty to plot all)
selected_phis = [0.66, 0.68, 0.70]  # ← edit as needed
if selected_phis:
    phis = sorted(phi for phi in phis_data if phi in selected_phis)
else:
    phis = sorted(phis_data.keys())

phi_markers = ['o', 's', '^', 'D', 'v', 'P', 'X'] 

# 3) Mapping of labels to data columns
species = {
    'Total': ('peak_tot', 'q_tot'),
    'AA':    ('peak_AA',  'q_AA'),
    'BB':    ('peak_BB',  'q_BB'),
    'AB':    ('peak_AB',  'q_AB'),
}

# 4) β‐axis ticks and labels
beta_ticks      = np.arange(0.5, 2.01, 0.1)
label_positions = [0.5, 1.0, 2.0]
beta_labels     = [
    f"{x:.1f}" if any(np.isclose(x, pos, atol=1e-6) for pos in label_positions)
    else ""
    for x in beta_ticks
]

# 5) Create figure and subplots, adjust margins via gridspec_kw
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

# 0) define your marker palette
phi_markers = ['o', 's', '^', 'D', 'v', 'P', 'X']  # extend if you have more φs
phi_colors  = ["#6c1f21", "#446986", "#284d26", '#984ea3',
               '#ff7f00', '#ffff33', '#a65628']  # extend as needed

# 6) Top row: peak heights
for idx, (label, (peak_col, _)) in enumerate(species.items()):
    ax = axes[0, idx]
    for i, phi in enumerate(phis):
        d = phis_data[phi]
        β, p = zip(*sorted(zip(d['beta'], d[peak_col])))
        m = phi_markers[i % len(phi_markers)]
        c = phi_colors[i % len(phi_colors)]
        ax.plot(β, p,
                marker=m,
                linestyle='-',
                markersize=6,
                color=c,
                label=fr'${phi:.2f}$')
    ax.grid(False)
    if idx == 0:
        ax.legend(loc='lower center', 
                  title=r'$\phi$', 
                  fontsize=fontsize-4,
                  title_fontsize=fontsize-4, 
                  frameon=False,
                  labelspacing=0.1,
                  columnspacing=0.2)
        ax.set_ylabel(r'$S(q)^{\mathrm{peak}}$', fontsize=fontsize)

# 7) Bottom row: peak positions q
for idx, (label, (_, q_col)) in enumerate(species.items()):
    ax = axes[1, idx]
    for i, phi in enumerate(phis):
        d = phis_data[phi]
        β, q = zip(*sorted(zip(d['beta'],  d[q_col])))
        spacing = [2.0 * np.pi / val for val in q]
        m = phi_markers[i % len(phi_markers)]
        c = phi_colors[i % len(phi_colors)]
        ax.plot(β, spacing,
                marker=m,
                linestyle='-',
                markersize=6,
                color=c,
                label=fr'${phi:.2f}$')
    ax.set_xlabel(r'$\beta$', fontsize=fontsize, labelpad=-3)
    ax.set_xscale('log')
    ax.set_xticks(beta_ticks)
    ax.set_xticklabels([f"${lbl}$" if lbl else "" for lbl in beta_labels],
                       fontsize=fontsize)
    ax.xaxis.set_minor_locator(LogLocator(
        base=10, subs=np.arange(0.1, 1.0, 0.1), numticks=100))
    ax.grid(False)
    if idx == 0:
        ax.set_ylabel(r'$2\pi/q_{\mathrm{peak}}$', fontsize=fontsize)

# after you’ve created fig, axes..
axes[0, 0].set_title(r'$\mathrm{Total~Active}$', fontsize=fontsize)
axes[0, 1].set_title(r'$\mathrm{Small~(A-A)}$',    fontsize=fontsize)
axes[0, 2].set_title(r'$\mathrm{Large~(B-B)}$',    fontsize=fontsize)
axes[0, 3].set_title(r'$\mathrm{A-B}$',    fontsize=fontsize)

# after your fig, axes = plt.subplots(...) block, but before fig.savefig(...)
panel_labels = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']  # adjust if you have fewer/more panels
for ax, lab in zip(axes.flat, panel_labels):
    ax.text(
        -0.15, 1.06,               # x, y in Axes coords (slightly left & above the top‐left)
        rf"$\textbf{{{lab}}}$",    # bold letter via LaTeX
        transform=ax.transAxes,
        fontsize=fontsize,
        fontweight='bold'
    )


# 8) Save and show
fig.savefig('peak_active.pdf', dpi=600)
fig.savefig('peak_active.png', dpi=600)
plt.show()