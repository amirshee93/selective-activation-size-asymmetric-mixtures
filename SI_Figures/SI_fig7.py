#!/usr/bin/env python3
import os
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, AutoMinorLocator

# ---------------------------
# Plot settings
# ---------------------------
plt.rcParams['text.usetex']     = True
plt.rcParams['font.family']     = 'Helvetica'
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
fontsize    = 20
labelsize   = 18
cbar_font   = 16
COLORMAP    = 'magma'

CMAP_SEQ = 'RdBu_r'
CMAP_DIV = 'RdBu_r'

# ---------------------------
# Locate the data file
# ---------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
data_file = os.path.normpath(os.path.join(
    script_dir, '..', 'Fixed_Pe', 'density_fluctuations', 'density_metrics_overall.csv'
))
if not os.path.exists(data_file):
    raise FileNotFoundError(f"Could not find CSV at {data_file}")

# ---------------------------
# 1) Load data into dicts
# ---------------------------
phis, betas = set(), set()
data = {'all': {}, 'active': {}, 'passive': {}}

with open(data_file, newline='') as f:
    reader = csv.DictReader(f)
    for row in reader:
        phi   = float(row['phi'])
        beta  = float(row['size_ratio'])
        phis.add(phi)
        betas.add(beta)
        data['all']   [(phi, beta)] = float(row['fluct_all'])
        data['active'][(phi, beta)] = float(row['fluct_act'])
        data['passive'][(phi, beta)] = float(row['fluct_pas'])

# ---------------------------
# 2) Build sorted grids
# ---------------------------
phis   = np.array(sorted(phis))
betas  = np.array(sorted(betas))
Phi, Beta = np.meshgrid(phis, betas, indexing='xy')

# ---------------------------
# 3) Prepare Z arrays
# ---------------------------
Z = {}
for key in ['all', 'active', 'passive']:
    Z[key] = np.array([
        [ data[key].get((phi, beta), np.nan) for phi in phis ]
        for beta in betas
    ])

# ---------------------------
# 4) Build passive at 1/beta grid (closest-match)
# ---------------------------
Z_passive_inv = np.full_like(Z['passive'], np.nan)
for i, beta in enumerate(betas):
    inv_beta = 1.0 / beta
    idx = int(np.argmin(np.abs(betas - inv_beta)))
    Z_passive_inv[i, :] = Z['passive'][idx, :]

# ---------------------------
# 5) Compute difference: active(β) - passive(1/β)
# ---------------------------
Z['diff'] = Z['active'] - Z_passive_inv

# ---------------------------
# 6) Plot 4-panel heatmaps with square axes
# ---------------------------
metrics = ['all', 'active', 'passive']
titles  = [
    r'$\chi_{\mathrm{all}}$',
    r'$\chi_{\mathrm{a}}$',
    r'$\chi_{\mathrm{p}}$'
]

# figsize: width = 4*height to make each panel square
fig, axes = plt.subplots(1, 3, figsize=(12, 3),
    gridspec_kw={'left':0.06, 'right':0.97, 'bottom':0.17, 'top':0.87, 'wspace':0.35})

beta_ticks = [0.5, 1.0, 2.0]
xticks     = phis[::max(len(phis)//4, 1)]

beta_ticks = np.arange(0.5, 2.01, 0.1)
label_positions = [0.5, 1.0, 2.0]
beta_labels = [
    rf"${x:.1f}$" if any(np.isclose(x, pos, atol=1e-6) for pos in label_positions)
    else ""
    for x in beta_ticks
]

custom_phi_ticks = [0.65, 0.70]

for ax, key, title in zip(axes, metrics, titles):
    cmap = CMAP_DIV if key=='diff' else CMAP_SEQ
    im = ax.pcolormesh(Phi, Beta, Z[key], shading='auto', cmap=cmap)
    ax.set_title(title, fontsize=fontsize-2, pad=10)
    ax.set_yscale('log')
    ax.set_yticks(beta_ticks)
    ax.set_yticklabels([fr'${b:.1f}$' for b in beta_ticks], fontsize=labelsize)
    ax.yaxis.set_minor_locator(LogLocator(
        base=10, subs=np.arange(0.1,1.0,0.1), numticks=100))
    ax.set_ylabel(r'$\beta$', fontsize=fontsize)
    ax.set_xticks(xticks)
    ax.set_xticklabels([fr'${x:.2f}$' for x in xticks], fontsize=labelsize)
    ax.set_xlabel(r'$\phi$', fontsize=fontsize, labelpad=-10)
    # enforce square aspect ratio
    #ax.set_aspect('equal', 'box')
    ax.set_aspect((phis.max()-phis.min())/(np.log10(betas.max())-np.log10(betas.min())), 'box')
    cbar = fig.colorbar(im, ax=ax, pad=0.01, shrink=0.6)
    cbar.ax.tick_params(labelsize=cbar_font)
    ax.set_yticks(beta_ticks)
    ax.set_yticklabels(beta_labels, fontsize=labelsize)
    ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    # existing minor‑tick styling
    ax.tick_params(axis='both', which='minor', direction='in', length=2, labelsize=labelsize)
    # ← Add this line to set the **major** x‑tick label size:
    ax.tick_params(axis='x', which='major', labelsize=labelsize)
    ax.set_xticks(custom_phi_ticks)
    ax.set_xticklabels(
    [f"${φ:.2f}$" for φ in custom_phi_ticks],
    fontsize=labelsize
)


# ---------------------------
# 7) Panel labels a–d
# ---------------------------
for ax, lab in zip(axes, ['a','b','c']):
    ax.text(-0.15, 1.05, rf'$\textbf{{{lab}}}$',
            transform=ax.transAxes,
            fontsize=fontsize, fontweight='bold')

# ---------------------------
# 8) Save & show
# ---------------------------
fig.savefig('SI_fig7.pdf', dpi=300)
fig.savefig('SI_fig7.png', dpi=300)
plt.show()