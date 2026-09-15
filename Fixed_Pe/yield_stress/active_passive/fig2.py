#!/usr/bin/env python3
import os
import glob
import re
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import  FixedLocator, AutoMinorLocator, LogLocator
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

beta_values = [0.5, 0.54, 0.96, 1.04, 1.86, 2.0]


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
    phi_ac: {'marker': 'o', 'color': 'C6'},
    phi_bd: {'marker': 's', 'color': 'C7'},
    phi_ec: {'marker': 'D', 'color': 'C8'},
    phi_fc: {'marker': '^', 'color': 'C9'},
}

# ---------------------------
# Herschel–Bulkley model & helpers
# ---------------------------
def herschel_bulkley_model(sr, sigma_Y, k, n):
    return sigma_Y + k * sr**n

def compute_yield_stress(sr, st, max_rel_error=0.25):
    """
    Fit the Herschel–Bulkley model and return σ_Y only if
      2) the relative 1σ error on σ_Y is below max_rel_error.
    Otherwise returns np.nan.
    """

    # 2) fit model, retrieving both popt and covariance
    popt, pcov = curve_fit(
        herschel_bulkley_model,
        sr, st,
        p0=[1e-4, 1.0, 0.5],
        bounds=([0, 0, 0], [np.inf, np.inf, 1])
    )

    sigma_Y, k, n = popt
    # standard error on sigma_Y
    sigma_Y_err = np.sqrt(np.diag(pcov))[0]

    # 3) enforce relative‐error threshold
    if sigma_Y > 0 and (sigma_Y_err / sigma_Y) < max_rel_error:
        return sigma_Y
    else:
        return np.nan

# ---------------------------
# CSV loader (no pandas)
# ---------------------------
def load_csv_arrays(fn):
    """Reads a CSV with headers 'shear_rate', 'sigma_xy_mean', returns two numpy arrays."""
    with open(fn, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        i_sr = header.index('shear_rate')
        i_sy = header.index('sigma_xy_mean')
        sr_list, sy_list = [], []
        for row in reader:
            if not row or row[0].startswith('#'):
                continue
            sr_list.append(float(row[i_sr]))
            sy_list.append(float(row[i_sy]))
    return np.array(sr_list), np.array(sy_list)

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
# Load all data into nested dict: data[φ][β] -> (sr_array, st_array)
# ---------------------------
data = {φ: {} for φ in phi_list}
for f in all_files:
    mφ = re.search(r"phi_([0-9]+(?:\.[0-9]+)?)_", f)
    mβ = re.search(r"beta_([0-9]+(?:\.[0-9]+)?)\.csv$", f)
    if mφ and mβ:
        φ = float(mφ.group(1))
        β = float(mβ.group(1))
        data[φ][β] = load_csv_arrays(f)

# ---------------------------
# Build yield‐stress matrix (rows=β, cols=φ)
# ---------------------------
yield_matrix = np.full((len(beta_list), len(phi_list)), np.nan)
for i, β in enumerate(beta_list):
    for j, φ in enumerate(phi_list):
        if β in data[φ]:
            sr, st = data[φ][β]
            yield_matrix[i, j] = compute_yield_stress(sr, st)

# ---------------------------
# Also build per‐φ lists for scatter panels
# ---------------------------
def list_for_phi(phi_val):
    betas = sorted(data[phi_val].keys())
    ys = [compute_yield_stress(*data[phi_val][b]) for b in betas]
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
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))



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

    ax1.plot(
        βs, σYs,
        linestyle='-',
        color=sty['color'],
        linewidth=1.0,
        alpha=0.9,
    )
ax1.set_ylabel(r'$\sigma_{_Y}$', fontsize=fontsize+2)
ax1.set_yscale('log')
ax1.set_xlabel(r'$\beta$', fontsize=fontsize+2)
ax1.text(-0.15, 1.02, r"$\textbf{a}$", transform=ax1.transAxes,
         fontsize=fontsize, fontweight='bold')
ax1.set_ylim(1e-4, 2.2e-3)
ax1.set_xlim(0.48, 2.1)
ax1.legend(
    title=r"$\phi$",
    fontsize=labelsize,
    title_fontsize=labelsize,
    loc='lower right',
    bbox_to_anchor=(1.05, -0.05),
    bbox_transform=ax1.transAxes,
    frameon=False,
    ncol=4,
    labelspacing=0.1,
    handletextpad=-0.1,
    columnspacing=0.2
)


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
cbar.ax.set_ylabel(r'$\sigma_{_Y}$', rotation=0, labelpad=-12, fontsize=fontsize+2)
cbar.ax.yaxis.set_label_coords(1.50, 1.25)
ax2.set_xlim(0.65, 0.72)
ax2.text(0.055, 0.55, r"$\textbf{Fluid}$", transform=ax2.transAxes,
         fontsize=fontsize, fontweight='bold', rotation = 0)
ax2.text(0.65, 0.45, r"$\textbf{Glass}$", transform=ax2.transAxes,
         fontsize=fontsize, fontweight='bold')

# ---------------------------
# Panel (c): σ_Y vs φ for selected β
# ---------------------------
marker_styles = ['^','>','o','H','D','s']

for i, β in enumerate(beta_values):
    # compute σ_Y(φ) for this β over all φ
    sigY_vs_phi = [
        compute_yield_stress(*data[φ][β]) if β in data[φ] else np.nan
        for φ in phi_list
    ]
    # define a small style dict for this β
    sty = {
        'marker': marker_styles[i],
        'color': f'C{i+4}',
    }
    # plot connecting line (optional)
    ax3.plot(
        phi_list, sigY_vs_phi,
        linestyle='-',
        color=sty['color'],
        linewidth=1.0,
        alpha=0.9,
    )
    # scatter with colored face + black edge
    ax3.scatter(
        phi_list, sigY_vs_phi,
        marker=sty['marker'],
        facecolors=sty['color'],
        edgecolors='black',
        s=point_size,
        linewidths=1.0,
        alpha=0.9,
        label=rf'${β:.2f}$'
    )

ax3.set_ylabel(r'$\sigma_{_Y}$', fontsize=fontsize+2)
ax3.set_xscale('linear')
ax3.xaxis.set_major_locator(FixedLocator(phi_list))
ax3.xaxis.set_minor_locator(AutoMinorLocator(2))
ax3.tick_params(axis='x', which='major', labelsize=labelsize, length=4)
ax3.tick_params(axis='x', which='minor', length=2)
ax3.set_xticklabels([f"${φ:.2f}$" for φ in phi_list])

ax3.set_ylabel(r'$\sigma_{_Y}$', fontsize=fontsize+2)
ax3.set_yscale('log')
ax3.set_xlabel(r'$\phi$', fontsize=fontsize+2)
ax3.text(-0.15, 1.02, r"$\textbf{c}$", transform=ax3.transAxes,
         fontsize=fontsize, fontweight='bold')
ax3.set_xlim(0.675, 0.722)
ax3.set_ylim(1e-4, 2.5e-3)
ax3.legend(
    title=r"$\beta$",
    fontsize=labelsize,
    title_fontsize=labelsize,
    loc='lower right',
    frameon=False,
    ncol=3,
    labelspacing=0.1,
    handletextpad=-0.1,
    columnspacing=0.2
)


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


ax1.set_xticks(beta_ticks)
ax1.set_xticklabels(beta_labels, fontsize=labelsize)
ax1.tick_params(axis='both', which='both', labelsize=labelsize)

for ax in (ax2, ax4):
    ax.set_yticks(beta_ticks)
    ax.set_yticklabels(beta_labels, fontsize=labelsize)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    # existing minor‑tick styling
    ax.tick_params(axis='both', which='minor', direction='in', length=2, labelsize=labelsize)
    # ← Add this line to set the **major** x‑tick label size:
    ax.tick_params(axis='x', which='major', labelsize=labelsize)

# ---------------------------
# Finalize & save
# ---------------------------
plt.savefig('fig2.pdf', dpi=600)
plt.savefig('fig2.png', dpi=600)
plt.show()
