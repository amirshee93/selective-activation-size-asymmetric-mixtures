#!/usr/bin/env python3
import os
import re
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, LogLocator

# ---------------------------
# Plot settings
# ---------------------------
plt.rcParams['text.usetex']     = True
plt.rcParams['font.family']     = 'Helvetica'
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
fontsize   = 20
labelsize  = 16

# ---------------------------
# Data directory for stats CSVs
# ---------------------------
data_dir = '../Fixed_Pe/shear_stress_fluctuations/active_passive/data'

# ---------------------------
# Discover φ and β values from filenames
# ---------------------------
pattern = re.compile(r"stats_phi_([0-9]+\.[0-9]+)_size_([0-9]+(?:\.[0-9]+)?)\.csv")
phi_vals = set()
beta_vals = set()
for fn in os.listdir(data_dir):
    m = pattern.match(fn)
    if m:
        phi_vals.add(float(m.group(1)))
        beta_vals.add(float(m.group(2)))
phi_list = sorted(phi_vals)
beta_list = sorted(beta_vals)

# ---------------------------
# Compute bin edges for φ (linear) and β (log)
# ---------------------------
phi_edges = np.concatenate([
    [phi_list[0] - 0.5*(phi_list[1]-phi_list[0])],
    0.5*(np.array(phi_list[:-1]) + np.array(phi_list[1:])),
    [phi_list[-1] + 0.5*(phi_list[-1]-phi_list[-2])]
])
beta_edges = np.concatenate([
    [beta_list[0] * 0.9],
    0.5*(np.array(beta_list[:-1]) + np.array(beta_list[1:])),
    [beta_list[-1] * 1.1]
])

# ---------------------------
# Build skewness and kurtosis matrices for shear_rate = 1e-6
# ---------------------------
target_sr = 1e-6
skew_matrix = np.full((len(beta_list), len(phi_list)), np.nan)
kurtosis_matrix = np.full((len(beta_list), len(phi_list)), np.nan)
for i, β in enumerate(beta_list):
    for j, φ in enumerate(phi_list):
        fn = os.path.join(data_dir, f"stats_phi_{φ:.2f}_size_{β:.2f}.csv")
        if os.path.isfile(fn):
            with open(fn, newline='') as f:
                reader = csv.reader(f)
                header = next(reader)
                # Identify relevant columns
                try:
                    i_sr = header.index("Shear Rate")
                    i_sk = header.index("Skewness")
                    # try both possible kurtosis headers
                    try:
                        i_kr = header.index("Excess Kurtosis")
                    except ValueError:
                        i_kr = header.index("Kurtosis")
                except ValueError:
                    continue
                for row in reader:
                    try:
                        sr = float(row[i_sr])
                    except ValueError:
                        continue
                    if np.isclose(sr, target_sr, atol=1e-12):
                        # record skewness and kurtosis
                        try:
                            skew_matrix[i, j] = float(row[i_sk])
                        except ValueError:
                            skew_matrix[i, j] = np.nan
                        try:
                            kurtosis_matrix[i, j] = float(row[i_kr])
                        except ValueError:
                            kurtosis_matrix[i, j] = np.nan
                        break

# ---------------------------
# Ticks and labels setup
# ---------------------------
custom_phi_ticks = [0.62, 0.64, 0.66, 0.68, 0.70, 0.72]
beta_ticks = np.arange(0.5, 2.01, 0.1)
beta_labels = [rf"${x:.1f}$" if any(np.isclose(x, pos, atol=1e-6) for pos in [0.5,1.0,2.0]) else "" for x in beta_ticks]

# ---------------------------
# Plot two panels: skewness and kurtosis heatmaps
# ---------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Panel 1: Skewness
pcm1 = ax1.pcolormesh(phi_edges, beta_edges, skew_matrix, cmap='coolwarm', shading='auto', alpha=0.8)
ax1.set_xscale('linear')
ax1.set_yscale('log')
ax1.set_xlabel(r'$\phi$', fontsize=fontsize)
ax1.set_ylabel(r'$\beta = R_p / R_a$', fontsize=fontsize)
ax1.set_title(r"$\mathcal{S}_{\sigma}(\dot{\gamma}=10^{-6})$", pad=8, fontsize=fontsize+2)
ax1.text(-0.15, 1.02, r"\textbf{e}", transform=ax1.transAxes, fontsize=fontsize, fontweight='bold')
# Annotations
ax1.text(0.055, 0.45, r"$\textbf{Fluid}$", transform=ax1.transAxes, fontsize=fontsize, fontweight='bold')
ax1.text(0.65, 0.45, r"$\textbf{Glass}$", transform=ax1.transAxes, fontsize=fontsize, fontweight='bold')
# Colorbar
cbar1 = fig.colorbar(pcm1, ax=ax1, pad=0.03, shrink=0.8)
cbar1.ax.tick_params(labelsize=labelsize)
# Ticks
ax1.set_xticks(custom_phi_ticks)
ax1.set_xticklabels([f"${val:.2f}$" for val in custom_phi_ticks], fontsize=labelsize)
ax1.set_yticks(beta_ticks)
ax1.set_yticklabels(beta_labels, fontsize=labelsize)
ax1.tick_params(axis='x', which='minor', direction='in', length=2)

# Panel 2: Kurtosis
pcm2 = ax2.pcolormesh(phi_edges, beta_edges, kurtosis_matrix-3.0, cmap='coolwarm', shading='auto', alpha=0.8)
ax2.set_xscale('linear')
ax2.set_yscale('log')
ax2.set_xlabel(r'$\phi$', fontsize=fontsize)
ax2.set_ylabel(r'$\beta = R_p / R_a$', fontsize=fontsize)
ax2.set_title(r"$\mathcal{K}_{\sigma}(\dot{\gamma}=10^{-6})$", pad=8, fontsize=fontsize+2)
ax2.text(-0.15, 1.02, r"\textbf{f}", transform=ax2.transAxes, fontsize=fontsize, fontweight='bold')
# Annotations
ax2.text(0.055, 0.45, r"$\textbf{Fluid}$", transform=ax2.transAxes, fontsize=fontsize, fontweight='bold')
ax2.text(0.65, 0.45, r"$\textbf{Glass}$", transform=ax2.transAxes, fontsize=fontsize, fontweight='bold')
# Colorbar
cbar2 = fig.colorbar(pcm2, ax=ax2, pad=0.03, shrink=0.8)
cbar2.ax.tick_params(labelsize=labelsize)
# Ticks
ax2.set_xticks(custom_phi_ticks)
ax2.set_xticklabels([f"${val:.2f}$" for val in custom_phi_ticks], fontsize=labelsize)
ax2.set_yticks(beta_ticks)
ax2.set_yticklabels(beta_labels, fontsize=labelsize)
ax2.tick_params(axis='x', which='minor', direction='in', length=2)

ax1.xaxis.set_minor_locator(AutoMinorLocator(2))
ax2.xaxis.set_minor_locator(AutoMinorLocator(2))


# 1) Overlay contour at skewness = 0.5 on the heatmap
A, B = np.meshgrid(phi_list, beta_list)
cs = ax1.contour(
    A, B, skew_matrix,
    levels=[0.5],
    colors='black',
    linestyles='--',
    linewidths=1.5
)
ax1.clabel(cs, fmt={0.5: r'$\mathcal{S}_{\sigma}=0.5$'}, fontsize=labelsize)


# Contour at kurtosis = 0.5
cs2 = ax2.contour(
    A, B, kurtosis_matrix-3.0,
    levels=[0.5],
    colors='black', linestyles='--', linewidths=1.5
)
ax2.clabel(cs2, fmt={0.5: r'$\mathcal{K}_{\sigma}=0.5$'}, fontsize=labelsize)

ax1.set_ylim(0.485, 2.10)
ax2.set_ylim(0.485, 2.10)

# Final adjustments and save
plt.tight_layout()
plt.savefig('SI_fig7ef.pdf', dpi=300)
plt.savefig('SI_fig7ef.png', dpi=300)
plt.show()
