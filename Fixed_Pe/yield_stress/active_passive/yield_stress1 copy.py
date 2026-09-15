#!/usr/bin/env python3
import os
import glob
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from scipy.optimize import curve_fit

# ---------------------------
# Plot settings
# ---------------------------
plt.rcParams['text.usetex']     = True
plt.rcParams['font.family']     = 'Helvetica'
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
fontsize   = 22
labelsize  = 18
base_size  = 200  # base point size

# ---------------------------
# Volume fractions for scatter panels
# ---------------------------
phi_ac = 0.68
phi_bd = 0.69
phi_ec = 0.70
phi_fc = 0.71

# ---------------------------
# Styling per φ for scatter
# ---------------------------
style = {
    phi_ac: {'marker': 'o', 'color': 'C0'},
    phi_bd: {'marker': 'o', 'color': 'C1'},
    phi_ec: {'marker': 'o', 'color': 'C2'},
    phi_fc: {'marker': 'o', 'color': 'C3'},
}

# ---------------------------
# Herschel–Bulkley model & helpers
# ---------------------------
def herschel_bulkley_model(sr, sigma_Y, k, n):
    return sigma_Y + k * sr**n

def check_saturation(shear_rates, stresses, threshold=1.35):
    idx = np.argsort(shear_rates)
    sr  = np.array(shear_rates)[idx]
    st  = np.array(stresses)[idx]
    low = st[:5]
    rel = np.abs(np.diff(low) / low[:-1])
    return np.all(rel < threshold)

def compute_yield_stress(df):
    sr = df['shear_rate'].values
    st = df['sigma_xy_mean'].values
    if not check_saturation(sr, st):
        return np.nan
    popt, _ = curve_fit(
        herschel_bulkley_model,
        sr, st,
        p0=[1e-4, 1.0, 0.5],
        bounds=([0, 0, 0], [np.inf, np.inf, 1])
    )
    return popt[0]   # sigma_Y

# ---------------------------
# Transform helper for β < 1
# ---------------------------
def transform_beta_array(betas):
    return np.array([1/b if b < 1 else b for b in betas])

def transform_beta_value(b):
    return 1/b if b < 1 else b

# ---------------------------
# Data directory & discovery
# ---------------------------
data_dir = 'data'
all_files = glob.glob(os.path.join(data_dir, "shear_stress_phi_*.csv"))

phi_list = sorted({
    float(re.search(r"phi_([0-9]+(?:\.[0-9]+)?)_", f).group(1))
    for f in all_files
})
beta_list = sorted({
    float(re.search(r"beta_([0-9]+(?:\.[0-9]+)?)\.csv$", f).group(1))
    for f in all_files
})

# ---------------------------
# Load all data into nested dict: data[φ][β] -> DataFrame
# ---------------------------
data = {φ: {} for φ in phi_list}
for f in all_files:
    mφ = re.search(r"phi_([0-9]+(?:\.[0-9]+)?)_", f)
    mβ = re.search(r"beta_([0-9]+(?:\.[0-9]+)?)\.csv$", f)
    if mφ and mβ:
        φ = float(mφ.group(1))
        β = float(mβ.group(1))
        data[φ][β] = pd.read_csv(f)

# ---------------------------
# Build per‐φ lists for scatter panels
# ---------------------------
def list_for_phi(phi_val):
    betas = sorted(data[phi_val].keys())
    ys = [compute_yield_stress(data[phi_val][b]) for b in betas]
    return betas, ys

beta_ac, yield_ac = list_for_phi(phi_ac)
beta_bd, yield_bd = list_for_phi(phi_bd)
beta_ec, yield_ec = list_for_phi(phi_ec)
beta_fc, yield_fc = list_for_phi(phi_fc)

# ---------------------------
# Helper to style scatter axes
# ---------------------------
def style_axis(ax):
    ax.set_xscale('log')
    ax.tick_params(axis='both',labelsize=labelsize, direction='in',
                   which='both', top=False, right=False)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))

# ---------------------------
# Create figure & axes
# ---------------------------
fig, ax1 = plt.subplots(1, 1, figsize=(8, 6))
fig.subplots_adjust(left=0.105, right=0.985,
                    bottom=0.10, top=0.94)

# ---------------------------
# Panel (a): σ_Y vs β (with β<1 → 1/β), point size ∝ β
# ---------------------------
style_axis(ax1)
for φ, βs, σYs in [
    (phi_ac, beta_ac, yield_ac),
    (phi_bd, beta_bd, yield_bd),
    (phi_ec, beta_ec, yield_ec),
    (phi_fc, beta_fc, yield_fc),
]:
    sty = style[φ]
    βs_plot = transform_beta_array(βs)
    # now size ∝ original β, not the transformed
    sizes = base_size * np.array(βs)
    ax1.scatter(
        βs_plot, σYs,
        marker=sty['marker'],
        edgecolors='black', facecolors=sty['color'],
        s=sizes, linewidths=1.0, alpha=0.9,
        label=r"${:.2f}$".format(φ)
    )

ax1.set_ylabel(r'$\sigma_{_Y}$', fontsize=fontsize+2, labelpad=-5)
ax1.set_yscale('log')
ax1.set_xlabel(r'$\beta$ (\textbf{or} $1/\beta$ if $\beta<1$)', fontsize=fontsize+2, labelpad=-2)
ax1.text(-0.15, 1.02, r"$\textbf{a}$", transform=ax1.transAxes,
         fontsize=fontsize, fontweight='bold')
ax1.set_ylim(1e-4, 2.2e-3)
ax1.set_xlim(0.98, 2.1)

ax1.legend(
    title=r"$\phi$",
    fontsize=fontsize,
    title_fontsize=fontsize,
    loc='lower right',
    bbox_to_anchor=(0.20, 0.010),
    frameon=False,
    ncol=1,
    labelspacing=0.5,
    handletextpad=-0.1,
    columnspacing=0.2
)

# dashed verticals at key β (transform if <1)
manuals = [
    (1.29, 2e-4, 'C0'),
    (1.49, 3.5e-4, 'C1'),
    (1.86, 1.85e-4, 'C2'),
    (0.62, 1.85e-4, 'C0'),
]
for beta_manual, y_max_manual, col in manuals:
    x_val = transform_beta_value(beta_manual)
    ax1.vlines(x_val,
               1e-5,
               y_max_manual,
               linestyle='--',
               linewidth=1.5,
               color=col,
               alpha=0.8)

# Tick customization
beta_ticks = np.arange(1.0, 2.01, 0.1)
label_positions = [1.0, 1.5, 2.0]
beta_labels = [
    rf"${x:.1f}$" if any(np.isclose(x, pos, atol=1e-6) for pos in label_positions)
    else ""
    for x in beta_ticks
]
ax1.set_xticks(beta_ticks)
ax1.set_xticklabels(beta_labels, fontsize=labelsize)
ax1.tick_params(axis='both', which='both', labelsize=labelsize)

# ---------------------------
# Finalize & save
# ---------------------------
plt.savefig('yield_stress_beta_sized_by_beta.pdf', dpi=600)
plt.savefig('yield_stress_beta_sized_by_beta.png', dpi=600)
plt.show()
