#!/usr/bin/env python3
# check.py: compute yield stress data collapse with per-α markers and per-β colormap

import os
import glob
import re
import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# ---------------------------
# Plot & data settings
# ---------------------------
N = 1000  # total particle number
fixed_phi = 0.69

plt.rcParams['text.usetex'] = True
plt.rcParams['font.family'] = 'Helvetica'
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
fontsize = 20
labelsize = 16
point_size = 50

# ---------------------------
# CSV loader and fitting
# ---------------------------
def load_csv_arrays(fn):
    sr_list, st_list = [], []
    with open(fn, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        i_sr = header.index('shear_rate')
        i_st = header.index('sigma_xy_mean')
        for row in reader:
            if not row or row[0].startswith('#'):
                continue
            sr_list.append(float(row[i_sr]))
            st_list.append(float(row[i_st]))
    return np.array(sr_list), np.array(st_list)


def herschel_bulkley_model(sr, sigma_Y, k, n):
    return sigma_Y + k * sr**n


def compute_yield_stress(sr, st, max_rel_error=0.25):
    try:
        popt, pcov = curve_fit(
            herschel_bulkley_model, sr, st,
            p0=[1e-4, 1.0, 0.5],
            bounds=([0, 0, 0], [np.inf, np.inf, 1])
        )
        sigma_Y = popt[0]
        sigma_Y_err = np.sqrt(np.diag(pcov))[0]
        if sigma_Y > 0 and (sigma_Y_err / sigma_Y) < max_rel_error:
            return sigma_Y
    except Exception:
        pass
    return np.nan

# ---------------------------
# Discover data files
# ---------------------------
data_dir = '../Fixed_phi/shear_stress'
all_files = glob.glob(os.path.join(data_dir, 'shear_stress_nr_*.csv'))

# Extract unique α and β lists, then remove α=0 and α=1
nr_list = sorted({
    round(float(re.search(r'nr_([0-9]+(?:\.[0-9]+)?)_beta', f).group(1)), 4)
    for f in all_files
})
nr_list = [alpha for alpha in nr_list if alpha not in (0.0, 1.0)]

beta_list = sorted({
    round(float(re.search(r'beta_([0-9]+(?:\.[0-9]+)?)\.csv', f).group(1)), 4)
    for f in all_files
})

# ---------------------------
# Load raw data into dict
# ---------------------------
data = {nr: {} for nr in nr_list}
for fn in all_files:
    mnr = re.search(r'nr_([0-9]+(?:\.[0-9]+)?)_beta', fn)
    mb  = re.search(r'beta_([0-9]+(?:\.[0-9]+)?)\.csv', fn)
    if mnr and mb:
        nr = round(float(mnr.group(1)), 4)
        beta = round(float(mb.group(1)), 4)
        if nr in data:
            data[nr][beta] = load_csv_arrays(fn)

# ---------------------------
# Compute yield_matrix
# ---------------------------
yield_matrix = np.full((len(beta_list), len(nr_list)), np.nan)
for i, beta in enumerate(beta_list):
    for j, nr in enumerate(nr_list):
        if beta in data[nr]:
            sr, st = data[nr][beta]
            yield_matrix[i, j] = compute_yield_stress(sr, st)

# ---------------------------
# Prepare for plotting
# ---------------------------
# Marker map per alpha
markers = ['o', 's', 'D', '^', 'v', 'H', 'X', 'P', '*']
marker_map = {alpha: markers[idx % len(markers)] for idx, alpha in enumerate(nr_list)}

# Colormap per beta
cmap = plt.cm.viridis
norm = plt.Normalize(vmin=min(beta_list), vmax=max(beta_list))

# ---------------------------
# Plot data collapse
# ---------------------------
fig, ax = plt.subplots(figsize=(8, 6))
for i, beta in enumerate(beta_list):
    for j, alpha in enumerate(nr_list):
        σY = yield_matrix[i, j]
        if np.isnan(σY):
            continue
        collapse = (alpha / (1 - alpha)) * (1 / beta**3)
        ax.loglog(
            collapse,
            σY,
            marker=marker_map[alpha],
            linestyle='None',
            markersize=8,
            color=cmap(norm(beta)),
            alpha=0.8
        )

# Colorbar for beta
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax, pad=0.02)
cbar.set_label(r'$\beta = R_p/R_a$', fontsize=labelsize)
cbar.ax.tick_params(labelsize=labelsize)

# Legend for alpha markers
handles = [
    plt.Line2D([], [], marker=marker_map[a], color='k', linestyle='None',
               markersize=8, label=rf'$\alpha={a:.2f}$')
    for a in nr_list
]
ax.legend(
    handles=handles,
    title=rf'$\alpha = N_a/N$',
    fontsize=labelsize,
    title_fontsize=labelsize,
    frameon=False,
    ncol=3,
    loc='lower left'
)

ax.set_ylim(0.00008,0.0013)

ax.set_xlabel(r'$\displaystyle \frac{N_a R_a^3}{N_p R_p^3}$', fontsize=fontsize)
ax.set_ylabel(r'$\sigma_Y$', fontsize=fontsize)
ax.tick_params(labelsize=labelsize)
ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
plt.tight_layout()

# Save and show
plt.savefig('yield_stress_collapse.png', dpi=600)
plt.show()
