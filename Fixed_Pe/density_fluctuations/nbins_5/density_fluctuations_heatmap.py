#!/usr/bin/env python3
import os
import csv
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
fontsize    = 20
labelsize   = 18
cbar_font   = 16
COLORMAP    = 'coolwarm'

# ---------------------------
# Locate the data file
# ---------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
data_file = os.path.normpath(os.path.join(
    script_dir, 'density_metrics_overall.csv'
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
    # find index of the closest beta to inv_beta
    idx = int(np.argmin(np.abs(betas - inv_beta)))
    Z_passive_inv[i, :] = Z['passive'][idx, :]

# ---------------------------
# 5) Compute difference: active(β) - passive(1/β)
# ---------------------------
Z['diff'] = Z['active'] - Z_passive_inv

# ---------------------------
# 6) Plot 4-panel heatmaps
# ---------------------------
metrics = ['all', 'active', 'passive', 'diff']
titles  = [
    r'$\chi_{\mathrm{all}}$',
    r'$\chi_{\mathrm{active}}$',
    r'$\chi_{\mathrm{passive}}$',
    r'$\chi_{\mathrm{active}}(\beta)\;-\;\chi_{\mathrm{passive}}(1/\beta)$'
]

fig, axes = plt.subplots(1, 4, figsize=(20,5),
    gridspec_kw={'left':0.05, 'right':0.98, 'bottom':0.16, 'top':0.88, 'wspace':0.3})

beta_ticks = [0.5, 1.0, 2.0]
xticks     = phis[::max(len(phis)//4, 1)]

for ax, key, title in zip(axes, metrics, titles):
    im = ax.pcolormesh(Phi, Beta, Z[key], shading='auto', cmap=COLORMAP)
    ax.set_title(title, fontsize=fontsize)
    ax.set_yscale('log')
    ax.set_yticks(beta_ticks)
    ax.set_yticklabels([fr'${b:.1f}$' for b in beta_ticks], fontsize=labelsize)
    ax.yaxis.set_minor_locator(LogLocator(
        base=10, subs=np.arange(0.1,1.0,0.1), numticks=100))
    if key == 'all':
        ax.set_ylabel(r'$\beta$', fontsize=fontsize)
    ax.set_xticks(xticks)
    ax.set_xticklabels([fr'${x:.2f}$' for x in xticks], fontsize=labelsize)
    ax.set_xlabel(r'$\phi$', fontsize=fontsize)
    cbar = fig.colorbar(im, ax=ax, pad=0.01)
    cbar.ax.tick_params(labelsize=cbar_font)

# ---------------------------
# 7) Panel labels a–d
# ---------------------------
for ax, lab in zip(axes, ['a','b','c','d']):
    ax.text(-0.15, 1.05, rf'$\mathbf{{{lab}}}$',
            transform=ax.transAxes,
            fontsize=fontsize, fontweight='bold')

# ---------------------------
# 8) Save & show
# ---------------------------
fig.savefig('density_fluctuation_heatmaps_4panel_diff.pdf', dpi=600)
fig.savefig('density_fluctuation_heatmaps_4panel_diff.png', dpi=600)
plt.show()
