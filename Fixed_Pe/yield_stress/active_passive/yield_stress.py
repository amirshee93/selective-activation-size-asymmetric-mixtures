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
fontsize   = 20
labelsize  = 14
point_size = 50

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
    phi_bd: {'marker': 's', 'color': 'C1'},
    phi_ec: {'marker': 'D', 'color': 'C2'},
    phi_fc: {'marker': '^', 'color': 'C3'},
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
    sr = np.asarray(df['shear_rate'].values, float)
    st = np.asarray(df['sigma_xy_mean'].values, float)
    mask = np.isfinite(sr) & np.isfinite(st) & (sr > 0)
    sr, st = sr[mask], st[mask]
    if sr.size < 4 or not check_saturation(sr, st):
        return np.nan
    try:
        popt, pcov = curve_fit(
            herschel_bulkley_model,
            sr, st,
            p0=[1e-4, 1.0, 0.5],
            bounds=([0, 0, 0], [np.inf, np.inf, 1]),
            maxfev=20000,
        )
    except Exception:
        return np.nan
    sigma_Y = float(popt[0])
    err = float(np.sqrt(np.diag(pcov))[0])
    if sigma_Y > 0 and np.isfinite(err) and err / sigma_Y < 0.25:
        return sigma_Y
    return np.nan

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
# Build yield‐stress matrix (rows=β, cols=φ)
# ---------------------------
yield_matrix = np.full((len(beta_list), len(phi_list)), np.nan)
for i, β in enumerate(beta_list):
    for j, φ in enumerate(phi_list):
        if β in data[φ]:
            yield_matrix[i, j] = compute_yield_stress(data[φ][β])

# ---------------------------
# Also build per‐φ lists for scatter panels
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
# shear‐rate of interest (for viscosity‐like panels)
# ---------------------------
sr0 = 1e-6
yield_visc_matrix = yield_matrix / sr0
yield_visc_ac = [y/sr0 for y in yield_ac]
yield_visc_bd = [y/sr0 for y in yield_bd]
yield_visc_ec = [y/sr0 for y in yield_ec]
yield_visc_fc = [y/sr0 for y in yield_fc]

# ---------------------------
# Compute bin edges for φ (linear) and β (log)
# ---------------------------
φ_edges = np.concatenate([
    [phi_list[0] - 0.5*(phi_list[1]-phi_list[0])],
    0.5*(np.array(phi_list[:-1]) + np.array(phi_list[1:])),
    [phi_list[-1] + 0.5*(phi_list[-1]-phi_list[-2])]
])
β_edges = np.concatenate([
    [beta_list[0] * 0.9],
    0.5*(np.array(beta_list[:-1]) + np.array(beta_list[1:])),
    [beta_list[-1] * 1.1]
])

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
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(8, 6))
fig.subplots_adjust(left=0.105, right=0.985,
                    bottom=0.10, top=0.94,
                    wspace=0.40, hspace=0.40)

# ---------------------------
# Panel (a): σ_Y vs β scatter for all φ
# ---------------------------
style_axis(ax1)
for φ, βs, σYs in [
    (phi_ac, beta_ac, yield_ac),
    (phi_bd, beta_bd, yield_bd),
    (phi_ec, beta_ec, yield_ec),
    (phi_fc, beta_fc, yield_fc),
]:
    sty = style[φ]
    ax1.scatter(βs, σYs,
                marker=sty['marker'],
                edgecolors='black', facecolors=sty['color'],
                s=point_size, linewidths=1.0, alpha=0.9,
                label=r"${:.2f}$".format(φ))
ax1.set_ylabel(r'$\sigma_{_Y}$', fontsize=fontsize+2)
ax1.set_yscale('log')
ax1.set_xlabel(r'$\beta$', fontsize=fontsize+2)
ax1.text(-0.15, 1.02, r"$\textbf{a}$", transform=ax1.transAxes,
         fontsize=fontsize, fontweight='bold')
ax1.set_ylim(1e-5, 2.2e-3)
ax1.set_xlim(0.48, 2.1)

ax1.legend(
    title=r"$\phi$",
    fontsize=labelsize,
    title_fontsize=labelsize,
    loc='lower right',
    bbox_to_anchor=(0.60, 0.010),
    bbox_transform=ax1.transAxes,
    frameon=False,
    ncol=1,
    labelspacing=0.1,
    handletextpad=-0.1,
    columnspacing=0.2
)

beta_manual   = 1.29
y_max_manual  = 2e-4        
y_min_axis    = 0.00001


ax1.vlines(beta_manual,
           y_min_axis,   # segment starts at the bottom
           y_max_manual, # and goes up to this manual ymax
           linestyle='--',
           linewidth=1.5,
           color='C0',
           alpha=0.8)



beta_manual   = 1.49
y_max_manual  = 3.5e-4        
y_min_axis    = 0.00001


ax1.vlines(beta_manual,
           y_min_axis,   # segment starts at the bottom
           y_max_manual, # and goes up to this manual ymax
           linestyle='--',
           linewidth=1.5,
           color='C1',
           alpha=0.8)

beta_manual   = 1.86
y_max_manual  = 1.85e-4        
y_min_axis    = 0.00001


ax1.vlines(beta_manual,
           y_min_axis,   # segment starts at the bottom
           y_max_manual, # and goes up to this manual ymax
           linestyle='--',
           linewidth=1.5,
           color='C2',
           alpha=0.8)


beta_manual   = 0.62
y_max_manual  = 1.85e-4        
y_min_axis    = 0.00001


ax1.vlines(beta_manual,
           y_min_axis,   # segment starts at the bottom
           y_max_manual, # and goes up to this manual ymax
           linestyle='--',
           linewidth=1.5,
           color='C0',
           alpha=0.8)



# ---------------------------
# Panel (b): heatmap of σ_Y over φ–β plane
# ---------------------------
pcm = ax2.pcolormesh(φ_edges, β_edges, yield_matrix,
                     cmap='coolwarm_r', alpha=0.8, shading='auto')
ax2.set_xscale('linear')
ax2.set_yscale('log')
ax2.set_xlabel(r'$\phi$', fontsize=fontsize)
ax2.set_ylabel(r'$\beta$', fontsize=fontsize)
ax2.text(-0.15, 1.02, r"$\textbf{b}$", transform=ax2.transAxes,
         fontsize=fontsize, fontweight='bold')
cbar = fig.colorbar(pcm, ax=ax2, pad=0.02, shrink=0.8)
cbar.ax.tick_params(labelsize=labelsize)
cbar.ax.set_ylabel(r'$\sigma_{_Y}$', rotation=90, labelpad=12)
ax2.set_xlim(0.60, 0.72)
ax2.text(0.10, 0.45, r"$\textbf{Fluid}$", transform=ax2.transAxes,
         fontsize=fontsize, fontweight='bold')
ax2.text(0.65, 0.45, r"$\textbf{Glass}$", transform=ax2.transAxes,
         fontsize=fontsize, fontweight='bold')

cbar.ax.text(
    2, 1.2,
    r'$\sigma_{_Y}$',
    transform=cbar.ax.transAxes,
    fontsize=fontsize,
    va='top',      # align the top of the text to y=0.0
    ha='center'    # center horizontally
)

# ---------------------------
# Panel (c): η_Y vs β scatter for all φ
# ---------------------------
style_axis(ax3)
for φ, βs, ηYs in [
    (phi_ac, beta_ac, yield_visc_ac),
    (phi_bd, beta_bd, yield_visc_bd),
    (phi_ec, beta_ec, yield_visc_ec),
    (phi_fc, beta_fc, yield_visc_fc),
]:
    sty = style[φ]
    ax3.scatter(βs, ηYs,
                marker=sty['marker'],
                edgecolors='black', facecolors=sty['color'],
                s=point_size, linewidths=1.0, alpha=0.9,
                label=r"${:.2f}$".format(φ))
ax3.set_ylabel(r'$\eta_{_Y}$', fontsize=fontsize+2)
ax3.set_yscale('log')
ax3.set_xlabel(r'$\beta$', fontsize=fontsize+2)
ax3.text(-0.15, 1.02, r"$\textbf{c}$", transform=ax3.transAxes,
         fontsize=fontsize, fontweight='bold')
ax3.set_ylim(1e1, 2.2e3)
ax3.set_xlim(0.48, 2.1)
ax3.legend(
    title=r"$\phi$",
    fontsize=labelsize,
    title_fontsize=labelsize,
    loc='lower right',
    bbox_to_anchor=(0.60, 0.010),
    bbox_transform=ax3.transAxes,
    frameon=False,
    ncol=1,
    labelspacing=0.1,
    handletextpad=-0.2,
    columnspacing=0.2
)


beta_manual   = 1.29
y_max_manual  = 200       
y_min_axis    = 10


ax3.vlines(beta_manual,
           y_min_axis,   # segment starts at the bottom
           y_max_manual, # and goes up to this manual ymax
           linestyle='--',
           linewidth=1.5,
           color='C0',
           alpha=0.8)



beta_manual   = 1.49
y_max_manual  = 350        
y_min_axis    = 10


ax3.vlines(beta_manual,
           y_min_axis,   # segment starts at the bottom
           y_max_manual, # and goes up to this manual ymax
           linestyle='--',
           linewidth=1.5,
           color='C1',
           alpha=0.8)

beta_manual   = 1.86
y_max_manual  = 200      
y_min_axis    = 10


ax3.vlines(beta_manual,
           y_min_axis,   # segment starts at the bottom
           y_max_manual, # and goes up to this manual ymax
           linestyle='--',
           linewidth=1.5,
           color='C2',
           alpha=0.8)


beta_manual   = 0.62
y_max_manual  = 150        
y_min_axis    = 10


ax3.vlines(beta_manual,
           y_min_axis,   # segment starts at the bottom
           y_max_manual, # and goes up to this manual ymax
           linestyle='--',
           linewidth=1.5,
           color='C0',
           alpha=0.8)





# ---------------------------
# Panel (d): heatmap of η_Y over φ–β plane
# ---------------------------
pcm2 = ax4.pcolormesh(φ_edges, β_edges, yield_visc_matrix,
                      cmap='coolwarm_r', alpha=0.8, shading='auto')
ax4.set_xscale('linear')
ax4.set_yscale('log')
ax4.set_xlabel(r'$\phi$', fontsize=fontsize)
ax4.set_ylabel(r'$\beta$', fontsize=fontsize)
ax4.text(-0.15, 1.02, r"$\textbf{d}$", transform=ax4.transAxes,
         fontsize=fontsize, fontweight='bold')
cbar2 = fig.colorbar(pcm2, ax=ax4, pad=0.02, shrink=0.8)
cbar2.ax.tick_params(labelsize=labelsize)
cbar2.ax.set_ylabel(r'$\eta_Y\,(\dot\gamma=10^{-6})$', rotation=90, labelpad=12)
ax4.set_xlim(0.60, 0.72)
ax4.text(0.10, 0.45, r"$\textbf{Fluid}$", transform=ax4.transAxes,
         fontsize=fontsize, fontweight='bold')
ax4.text(0.65, 0.45, r"$\textbf{Glass}$", transform=ax4.transAxes,
         fontsize=fontsize, fontweight='bold')


cbar2.ax.text(
    2, 1.2,
    r'$\eta_{_Y}$',
    transform=cbar2.ax.transAxes,
    fontsize=fontsize,
    va='top',      # align the top of the text to y=0.0
    ha='center'    # center horizontally
)

# ---------------------------
# Ticks customization identical to original
# ---------------------------
beta_ticks = np.arange(0.5, 2.01, 0.1)
label_positions = [0.5, 1.0, 2.0]
beta_labels = [
    rf"${x:.1f}$" if any(np.isclose(x, pos, atol=1e-6) for pos in label_positions)
    else ""
    for x in beta_ticks
]

for ax in (ax1, ax3):
    ax.set_xticks(beta_ticks)
    ax.set_xticklabels(beta_labels, fontsize=labelsize)
    ax.tick_params(axis='both', which='both', labelsize=labelsize)

for ax in (ax2, ax4):
    ax.set_yticks(beta_ticks)
    ax.set_yticklabels(beta_labels, fontsize=labelsize)
    ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    # existing minor‑tick styling
    ax.tick_params(axis='both', which='minor', direction='in', length=4, labelsize=labelsize)
    # ← Add this line to set the **major** x‑tick label size:
    ax.tick_params(axis='x', which='major', labelsize=labelsize)
# ---------------------------
# Finalize & save
# ---------------------------
plt.savefig('yield_stress_phi_beta_heatmaps.pdf', dpi=600)
plt.savefig('yield_stress_phi_beta_heatmaps.png', dpi=600)
plt.show()
