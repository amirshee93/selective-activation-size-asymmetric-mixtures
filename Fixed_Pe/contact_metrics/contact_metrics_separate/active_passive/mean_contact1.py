#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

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
# Define input file (contact_metrics_overall.csv)
# ---------------------------
data_dir = "."
csv_path = os.path.join(data_dir, "contact_metrics_overall_separate.csv")
if not os.path.exists(csv_path):
    raise FileNotFoundError(f"❌ Error: The file {csv_path} does not exist. Please check the directory.")

# ---------------------------
# Load DataFrame and convert columns
# ---------------------------
df = pd.read_csv(csv_path)
for col in ["shear", "phi", "size_ratio", "Z_active_passive"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.dropna(subset=["shear", "phi", "size_ratio", "Z_active_passive"])

# ---------------------------
# Filter for shear = -6.0 (i.e., shear_rate = 10^(-6))
# ---------------------------
df_sr0 = df[df["shear"] == -6.0].copy()
if df_sr0.empty:
    raise ValueError("‼️ No rows found with shear = -6.0. Check that the CSV contains shear = -6.0.")

# ---------------------------
# Determine all available φ values ≥ 0.62 at sr0
# ---------------------------
phi_vals = sorted(df_sr0["phi"].unique())
phi_list = [φ for φ in phi_vals if φ >= 0.62]

if not phi_list:
    raise ValueError("‼️ No φ values ≥ 0.62 found at shear = -6.0.")

# ---------------------------
# Determine all available size_ratio (β) values at sr0
# ---------------------------
beta_vals = sorted(df_sr0["size_ratio"].unique())

# ---------------------------
# Build nested dict: contact_data[φ][β] = ⟨Z⟩ at sr0
# ---------------------------
contact_data = {φ: {} for φ in phi_list}
for φ in phi_list:
    df_phi = df_sr0[np.isclose(df_sr0["phi"], φ, atol=1e-6)]
    for β in beta_vals:
        df_phiβ = df_phi[np.isclose(df_phi["size_ratio"], β, atol=1e-6)]
        if not df_phiβ.empty:
            contact_data[φ][β] = df_phiβ["Z_active_passive"].mean()
        else:
            contact_data[φ][β] = np.nan

# ---------------------------
# Build scatter data per φ
# ---------------------------
scatter_data = {}
for φ in phi_list:
    betas = np.array(beta_vals)
    Zs = np.array([contact_data[φ][β] for β in beta_vals])
    mask = ~np.isnan(Zs)
    scatter_data[φ] = (betas[mask], Zs[mask])

# ---------------------------
# Build full heatmap matrix: rows=β, cols=φ
# ---------------------------
phi_array = np.array(phi_list)
beta_array = np.array(beta_vals)

contact_matrix = np.full((len(beta_array), len(phi_array)), np.nan)
for i, β in enumerate(beta_array):
    for j, φ in enumerate(phi_array):
        contact_matrix[i, j] = contact_data[φ][β]

# ---------------------------
# Compute bin edges for φ (linear) and β (log)
# ---------------------------
# φ edges (linear spacing)
dφ = np.diff(phi_array).mean() if len(phi_array) > 1 else 0.01
φ_edges = np.concatenate(([phi_array[0] - dφ/2], phi_array + dφ/2))

# β edges (log spacing)
logβ = np.log10(beta_array)
dlogβ = np.diff(logβ).mean() if len(logβ) > 1 else 0.01
β_edges = np.concatenate(([10 ** (logβ[0] - dlogβ/2)], 10 ** (logβ + dlogβ/2)))

# ---------------------------
# Generate styling for each φ
# ---------------------------
base_markers = ['*', 'o', 's', 'D', '^', 'h', 'v', '<', '>', 'p', 'X']
base_colors  = ['C0', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', 'C9', 'black']
num_phis = len(phi_list)
markers = [base_markers[i % len(base_markers)] for i in range(num_phis)]
colors  = [base_colors[i % len(base_colors)] for i in range(num_phis)]

style = {φ: {'marker': markers[i], 'color': colors[i]} for i, φ in enumerate(phi_list)}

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
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
fig.subplots_adjust(left=0.10, right=0.98,
                    bottom=0.12, top=0.93,
                    wspace=0.40)

# ---------------------------
# Panel (a): ⟨Z⟩ vs β scatter for all φ ≥ 0.62
# ---------------------------
style_axis(ax1)
for φ in phi_list:
    betas_plot, Zs_plot = scatter_data[φ]
    sty = style[φ]
    ax1.scatter(betas_plot, Zs_plot,
                marker=sty['marker'],
                edgecolors='black', facecolors=sty['color'],
                s=point_size, linewidths=1.0, alpha=0.9,
                label=rf"${φ:.2f}$")

ax1.set_ylabel(r"$\langle Z\rangle\,(\dot{\gamma}=10^{-6})$", fontsize=fontsize+2)
ax1.set_xlabel(r"$\beta$", fontsize=fontsize+2)
ax1.text(-0.15, 1.02, r"$\textbf{a}$", transform=ax1.transAxes,
         fontsize=fontsize, fontweight='bold')

ax1.legend(
    title=r"$\phi$",
    fontsize=labelsize,
    title_fontsize=labelsize,
    loc='lower right',
    bbox_to_anchor=(0.8, 0.03),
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
# Panel (b): heatmap of ⟨Z⟩ at sr0 over φ–β plane
# ---------------------------
pcm = ax2.pcolormesh(φ_edges, β_edges, contact_matrix,
                     cmap='coolwarm_r', alpha=0.8, shading='auto')
ax2.set_xscale('linear')
ax2.set_yscale('log')
ax2.set_xlabel(r"$\phi$", fontsize=fontsize, labelpad=0)
ax2.set_ylabel(r"$\beta$", fontsize=fontsize, labelpad=0)
ax2.text(-0.15, 1.02, r"$\textbf{b}$", transform=ax2.transAxes,
         fontsize=fontsize, fontweight='bold')

cbar = fig.colorbar(pcm, ax=ax2, pad=0.02, shrink=0.8)
cbar.ax.tick_params(labelsize=labelsize)
cbar.ax.text(
    -15, 1,
    r"$\langle Z\rangle(\dot{\gamma}=10^{-6})$",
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
# Tick formatting for β on both panels
# ---------------------------
beta_ticks = np.round(np.unique(np.linspace(beta_array.min(), beta_array.max(), 16)), 2)
label_positions = [beta_array.min(), beta_array.max()]
beta_labels = [
    rf"${x:.2f}$" if any(np.isclose(x, pos, atol=1e-6) for pos in label_positions)
    else ""
    for x in beta_ticks
]

# Scatter panel (x-axis)
ax1.set_xticks(beta_ticks)
ax1.set_xticklabels(beta_labels, fontsize=labelsize)

# Heatmap panel (y-axis)
ax2.set_yticks(beta_ticks)
ax2.set_yticklabels(beta_labels, fontsize=labelsize)

# ---------------------------
# Finalize & save
# ---------------------------
plt.savefig('mean_contact_phi_beta_scatter_heatmap_all_betas_phis.pdf', dpi=600)
plt.savefig('mean_contact_phi_beta_scatter_heatmap_all_betas_phis.png', dpi=600)
plt.show()
