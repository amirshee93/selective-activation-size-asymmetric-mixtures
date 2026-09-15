#!/usr/bin/env python3
import os
import glob
import re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, ScalarFormatter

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
phi_hc = 0.67   # new: panels (a) & (c)
phi_ac = 0.68
phi_bd = 0.69
phi_ec = 0.70
phi_fc = 0.71
phi_gc = 0.72

# ---------------------------
# Styling per φ for scatter
# ---------------------------
style = {
    phi_hc: {'marker': '*', 'color': 'C5'},
    phi_ac: {'marker': 'o', 'color': 'C0'},
    phi_bd: {'marker': 's', 'color': 'C1'},
    phi_ec: {'marker': 'D', 'color': 'C2'},
    phi_fc: {'marker': '^', 'color': 'C3'},
    phi_gc: {'marker': 'h', 'color': 'C4'},
}

# ---------------------------
# Data directory
# ---------------------------
data_dir = 'active_passive/data'

# ---------------------------
# Discover all φ and β values from filenames
# ---------------------------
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
# Load all data into nested dict: data[φ][β] -> structured numpy array
# ---------------------------
data = {φ: {} for φ in phi_list}
for fpath in all_files:
    mφ = re.search(r"phi_([0-9]+(?:\.[0-9]+)?)_", fpath)
    mβ = re.search(r"beta_([0-9]+(?:\.[0-9]+)?)\.csv$", fpath)
    if not (mφ and mβ):
        continue
    φ = float(mφ.group(1))
    β = float(mβ.group(1))

    # Use numpy.genfromtxt to load CSV with header
    # Assumes columns include 'shear_rate' and 'sigma_xy_mean'
    arr = np.genfromtxt(fpath, delimiter=',', names=True)
    data[φ][β] = arr

# ---------------------------
# Extract scatter-specific subsets
# ---------------------------
data_hc = data.get(phi_hc, {})
data_ac = data.get(phi_ac, {})
data_bd = data.get(phi_bd, {})
data_ec = data.get(phi_ec, {})
data_fc = data.get(phi_fc, {})
data_gc = data.get(phi_gc, {})

beta_hc = sorted(data_hc.keys())
beta_ac = sorted(data_ac.keys())
beta_bd = sorted(data_bd.keys())
beta_ec = sorted(data_ec.keys())
beta_fc = sorted(data_fc.keys())
beta_gc = sorted(data_gc.keys())

# ---------------------------
# shear rate of interest
# ---------------------------
sr0 = 1e-6

def stress_at_sr(arr, sr):
    """
    Given a structured array with fields 'shear_rate' and 'sigma_xy_mean',
    find the σ value at the shear rate closest to sr.
    """
    shear_rates = arr['shear_rate']
    idx = np.abs(shear_rates - sr).argmin()
    return arr['sigma_xy_mean'][idx]

# Compute stress & viscosity for scatter panels
stress_hc = [stress_at_sr(data_hc[b], sr0) for b in beta_hc]
stress_ac = [stress_at_sr(data_ac[b], sr0) for b in beta_ac]
stress_bd = [stress_at_sr(data_bd[b], sr0) for b in beta_bd]
stress_ec = [stress_at_sr(data_ec[b], sr0) for b in beta_ec]
stress_fc = [stress_at_sr(data_fc[b], sr0) for b in beta_fc]
stress_gc = [stress_at_sr(data_gc[b], sr0) for b in beta_gc]

visc_hc = [s / sr0 for s in stress_hc]
visc_ac = [s / sr0 for s in stress_ac]
visc_bd = [s / sr0 for s in stress_bd]
visc_ec = [s / sr0 for s in stress_ec]
visc_fc = [s / sr0 for s in stress_fc]
visc_gc = [s / sr0 for s in stress_gc]

# ---------------------------
# Build full heatmap matrices: rows=β, cols=φ
# ---------------------------
stress_matrix = np.full((len(beta_list), len(phi_list)), np.nan)
visc_matrix   = np.full_like(stress_matrix, np.nan)
for i, β in enumerate(beta_list):
    for j, φ in enumerate(phi_list):
        if β in data[φ]:
            arr = data[φ][β]
            σ = stress_at_sr(arr, sr0)
            stress_matrix[i, j] = σ
            visc_matrix[i, j]   = σ / sr0

# ---------------------------
# Compute bin edges for φ (linear) and β (log)
# ---------------------------
φ_edges = np.concatenate([
    [phi_list[0] - 0.5 * (phi_list[1] - phi_list[0])],
    0.5 * (np.array(phi_list[:-1]) + np.array(phi_list[1:])),
    [phi_list[-1] + 0.5 * (phi_list[-1] - phi_list[-2])]
])
β_edges = np.concatenate([
    [beta_list[0] * 0.9],
    0.5 * (np.array(beta_list[:-1]) + np.array(beta_list[1:])),
    [beta_list[-1] * 1.1]
])

# ---------------------------
# Helper to style scatter axes
# ---------------------------
def style_axis(ax):
    ax.set_xscale('log')
    ax.tick_params(axis='both', labelsize=labelsize, direction='in',
                   which='both', top=False, right=False)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))

# ---------------------------
# Create figure & axes
# ---------------------------
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(8, 8))
fig.subplots_adjust(left=0.105, right=0.985,
                    bottom=0.10, top=0.94,
                    wspace=0.35, hspace=0.35)

# ---------------------------
# Panel (a): σ vs β scatter for all φ
# ---------------------------
style_axis(ax1)
for φ, βs, σs in [
    (phi_hc, beta_hc, stress_hc),
    (phi_ac, beta_ac, stress_ac),
    (phi_bd, beta_bd, stress_bd),
    (phi_ec, beta_ec, stress_ec),
    (phi_fc, beta_fc, stress_fc),
    (phi_gc, beta_gc, stress_gc),
]:
    sty = style[φ]
    ax1.scatter(
        βs, σs,
        marker=sty['marker'],
        edgecolors='black', facecolors=sty['color'],
        s=point_size, linewidths=1.0, alpha=0.9,
        label=r"${:.2f}$".format(φ)
    )
ax1.set_ylabel(
    r'$\langle\sigma_{xy}\rangle\,(\dot{\gamma}=10^{-6})$',
    fontsize=fontsize + 2
)
ax1.set_yscale('log')
ax1.set_xlabel(r'$\beta$', fontsize=fontsize + 2)
ax1.text(-0.15, 1.02, r"$\textbf{c}$", transform=ax1.transAxes,
         fontsize=fontsize, fontweight='bold')
ax1.set_ylim(2e-5, 3e-3)

ax1.legend(
    title=r"$\phi$",
    fontsize=labelsize,
    title_fontsize=labelsize,
    loc='lower right',
    bbox_to_anchor=(0.8, 0.030),
    bbox_transform=ax1.transAxes,
    borderaxespad=0.0,
    borderpad=0.0,
    frameon=False,
    ncol=3,
    labelspacing=0.1,
    handletextpad=-0.2,
    columnspacing=0.2
)

# ---------------------------
# Panel (b): heatmap of σ at sr0 over φ–β plane
# ---------------------------
pcm = ax2.pcolormesh(
    φ_edges, β_edges, stress_matrix,
    cmap='coolwarm_r', alpha=0.8, shading='auto'
)
ax2.set_xscale('linear')
ax2.set_yscale('log')
ax2.set_xlabel(r'$\phi$', fontsize=fontsize, labelpad=0)
ax2.set_ylabel(r'$\beta$', fontsize=fontsize, labelpad=0)
ax2.text(-0.15, 1.02, r"$\textbf{d}$", transform=ax2.transAxes,
         fontsize=fontsize, fontweight='bold')
cbar = fig.colorbar(pcm, ax=ax2, pad=0.02, shrink=0.8)
cbar.ax.tick_params(labelsize=labelsize, rotation=0)
cbar.ax.text(
    -14, 0.99,
    r'$\langle\sigma_{xy}\rangle(\dot\gamma=10^{-6})$',
    transform=cbar.ax.transAxes,
    fontsize=fontsize,
    va='top',
    ha='center'
)

ax2.text(0.10, 0.45, r"$\textbf{Fluid}$", transform=ax2.transAxes,
         fontsize=fontsize, fontweight='bold')
ax2.text(0.65, 0.45, r"$\textbf{Glass}$", transform=ax2.transAxes,
         fontsize=fontsize, fontweight='bold')

# ---------------------------
# Panel (c): η vs β scatter for all φ
# ---------------------------
style_axis(ax3)
for φ, βs, ηs in [
    (phi_hc, beta_hc, visc_hc),
    (phi_ac, beta_ac, visc_ac),
    (phi_bd, beta_bd, visc_bd),
    (phi_ec, beta_ec, visc_ec),
    (phi_fc, beta_fc, visc_fc),
    (phi_gc, beta_gc, visc_gc),
]:
    sty = style[φ]
    ax3.scatter(
        βs, ηs,
        marker=sty['marker'],
        edgecolors='black', facecolors=sty['color'],
        s=point_size, linewidths=1.0, alpha=0.9,
        label=r"${:.2f}$".format(φ)
    )
ax3.set_ylabel(r'$\eta\,(\dot{\gamma}=10^{-6})$', fontsize=fontsize + 2)
ax3.set_yscale('log')
ax3.set_xlabel(r'$\beta$', fontsize=fontsize + 2)
ax3.text(-0.15, 1.02, r"$\textbf{g}$", transform=ax3.transAxes,
         fontsize=fontsize, fontweight='bold')
ax3.set_ylim(2e1, 3e3)

ax3.legend(
    title=r"$\phi$",
    fontsize=labelsize,
    title_fontsize=labelsize,
    loc='lower right',
    bbox_to_anchor=(0.8, 0.030),
    bbox_transform=ax3.transAxes,
    borderaxespad=0.0,
    borderpad=0.0,
    frameon=False,
    ncol=3,
    labelspacing=0.1,
    handletextpad=-0.2,
    columnspacing=0.2
)

# ---------------------------
# Panel (d): heatmap of η at sr0 over φ–β plane
# ---------------------------
pcm2 = ax4.pcolormesh(
    φ_edges, β_edges, visc_matrix,
    cmap='coolwarm_r', alpha=0.8, shading='auto'
)
ax4.set_xscale('linear')
ax4.set_yscale('log')
ax4.set_xlabel(r'$\phi$', fontsize=fontsize, labelpad=0)
ax4.set_ylabel(r'$\beta$', fontsize=fontsize, labelpad=0)
ax4.text(-0.15, 1.02, r"$\textbf{h}$", transform=ax4.transAxes,
         fontsize=fontsize, fontweight='bold')
cbar2 = fig.colorbar(pcm2, ax=ax4, pad=0.02, shrink=0.8)
cbar2.ax.tick_params(labelsize=labelsize, rotation=0)
cbar2.ax.text(
    -15, 1,
    r'$\eta(\dot\gamma=10^{-6})$',
    transform=cbar2.ax.transAxes,
    fontsize=fontsize,
    va='top',
    ha='center'
)

ax4.text(0.10, 0.45, r"$\textbf{Fluid}$", transform=ax4.transAxes,
         fontsize=fontsize, fontweight='bold')
ax4.text(0.65, 0.45, r"$\textbf{Glass}$", transform=ax4.transAxes,
         fontsize=fontsize, fontweight='bold')

# ---------------------------
# Ticks for β on x-axis (a & c) and y-axis (b & d)
# ---------------------------
for ax in (ax2, ax4):
    ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    ax.tick_params(axis='x', which='minor', direction='in', length=4, labelsize=labelsize)

beta_ticks = np.arange(0.5, 2.01, 0.1)
label_positions = [0.5, 1.0, 2.0]
beta_labels = [
    rf"${x:.1f}$" if any(np.isclose(x, pos, atol=1e-6) for pos in label_positions)
    else ""
    for x in beta_ticks
]

for ax in (ax1, ax3):
    ax.set_xscale('log')
    ax.set_xticks(beta_ticks)
    ax.set_xticklabels(beta_labels, fontsize=labelsize)
    ax.tick_params(axis='both', which='both', labelsize=labelsize)

for ax in (ax2, ax4):
    ax.set_yscale('log')
    ax.set_yticks(beta_ticks)
    ax.set_yticklabels(beta_labels, fontsize=labelsize)
    ax.tick_params(axis='both', which='both', labelsize=labelsize)

# ---------------------------
# Finalize & save
# ---------------------------
plt.savefig('shear_stress_phi_beta_heatmaps.pdf', dpi=600)
plt.savefig('shear_stress_phi_beta_heatmaps.png', dpi=600)
plt.show()
