#!/usr/bin/env python3
import csv
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from matplotlib.ticker import LogLocator

# ---------------------------
# Plot settings
# ---------------------------
plt.rcParams['text.usetex']     = True
plt.rcParams['font.family']     = 'Helvetica'
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
fontsize   = 20
labelsize = 18
cbar_font  = 16

# Colormap for heatmaps (choose any Matplotlib colormap)
COLORMAP = 'coolwarm'

# Path to grouped peaks data
fname = 'data/static_structure_grouped/grouped_phi_beta_peaks.csv'

# 1) Load data into dicts for each species
species = ['TT','AA','PP','AP']
peak = defaultdict(dict)
qval = defaultdict(dict)
phis = set()
betas = set()
with open(fname, newline='') as f:
    reader = csv.DictReader(f)
    for row in reader:
        phi = float(row['phi']); beta = float(row['beta'])
        phis.add(phi); betas.add(beta)
        for sp in species:
            peak[(sp,phi)][beta] = float(row[f'peak_{sp}'])
            qval[(sp,phi)][beta]  = float(row[f'q_{sp}'])

# 2) Build sorted grid
phis = np.array(sorted(phis))
betas = np.array(sorted(betas))
Phi, Beta = np.meshgrid(phis, betas, indexing='xy')

# 3) Prepare 2π/q arrays
spacing = {}
for sp in species:
    Z_peak = np.array([[peak[(sp,phi)][beta] for phi in phis] for beta in betas])
    Z_space= 2*np.pi/np.array([[qval[(sp,phi)][beta] for phi in phis] for beta in betas])
    spacing[sp] = (Z_peak, Z_space)

# 4) Create heatmap subplots (top panels only)
fig, axes = plt.subplots(1, 4, figsize=(16, 4),
                         gridspec_kw={'left':0.07,'right':0.97,'bottom':0.16,'top':0.89,'wspace':0.35})

# Define beta ticks and labels for log scale
beta_ticks = np.arange(betas.min(), betas.max()+0.1, 0.1)
label_positions = [0.5, 1.0, 2.0]
beta_labels = [f"{b:.1f}" if any(np.isclose(b, pos, atol=1e-6) for pos in label_positions) else "" for b in beta_ticks]

for j, sp in enumerate(species):
    ax = axes[j]
    Zp, _ = spacing[sp]
    im = ax.pcolormesh(Phi, Beta, Zp, shading='auto', cmap=COLORMAP)
    if j == 0:
        ax.set_title(r'$S_{\mathrm{peak}}$', fontsize=fontsize)
    else:
        ax.set_title(fr'$S_{{\mathrm{{peak}}}}^{{{sp}}}$', fontsize=fontsize)    
    ax.set_yscale('log')
    ax.set_yticks(beta_ticks)
    ax.set_yticklabels([fr'${lbl}$' if lbl else '' for lbl in beta_labels], fontsize=fontsize)
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(0.1,1.0,0.1), numticks=100))
    if j == 0:
        ax.set_ylabel(r'$\beta$', fontsize=fontsize)

    # X-axis major ticks and custom labels
    major_xticks = phis[::max(len(phis)//2, 1)]
    ax.set_xticks(major_xticks)
    xtick_labels = [fr"${val:.2f}$" for val in major_xticks]
    ax.set_xticklabels(xtick_labels, fontsize=labelsize)

  
    ax.set_xlabel(r'$\phi$', fontsize=fontsize)
    cbar = fig.colorbar(im, ax=ax, pad=0.01)
    cbar.ax.tick_params(labelsize=cbar_font)

# 5) Label panels a-d
for ax, lab in zip(axes, list('abcd')):
    ax.text(-0.15, 1.05, rf'$\mathbf{{{lab}}}$', transform=ax.transAxes,
            fontsize=fontsize, fontweight='bold')

# 6) Save & show
fig.savefig('peak_heights_top_panels.pdf', dpi=600)
fig.savefig('peak_heights_top_panels.png', dpi=600)
plt.show()
