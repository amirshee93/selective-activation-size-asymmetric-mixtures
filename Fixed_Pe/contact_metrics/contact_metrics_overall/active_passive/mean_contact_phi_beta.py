#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
# β‑values and φ’s
# ---------------------------
beta_values = [0.5, 0.54, 0.96, 1.04, 1.86, 2.0]
phi_ac = 0.68   # panel (a)
phi_bd = 0.69   # panel (b)

# ---------------------------
# Define input file
# ---------------------------
data_dir = "."
csv_path = os.path.join(data_dir, "contact_metrics_overall.csv")
if not os.path.exists(csv_path):
    raise FileNotFoundError(f"❌ Error: The file {csv_path} does not exist. Please check the directory.")

# ---------------------------
# Load DataFrame and convert columns
# ---------------------------
df_all = pd.read_csv(csv_path)

# Convert numeric columns
for col in ["shear", "phi", "size_ratio", "mean_contact_number"]:
    df_all[col] = pd.to_numeric(df_all[col], errors="coerce")

# Drop rows with NaNs in those columns
df_all = df_all.dropna(subset=["shear", "phi", "size_ratio", "mean_contact_number"])

# Convert 'shear' (which is log10 of the shear rate) into a positive shear_rate
df_all["shear_rate"] = 10 ** df_all["shear"]

# Keep only rows with positive shear_rate
df_all = df_all[df_all["shear_rate"] > 0]

# ---------------------------
# Load & filter DataFrame by β and φ
# ---------------------------
def load_filtered_df(df, beta_list, phi_value, tol=1e-6):
    """
    Filters the master DataFrame for each β in beta_list at phi ≈ phi_value.
    Returns a dict mapping β to the filtered DataFrame containing columns
    'shear_rate' and 'mean_contact_number'.
    """
    out = {}
    for β in beta_list:
        mask = (
            np.isclose(df["phi"], phi_value, atol=tol)
            & np.isclose(df["size_ratio"], β, atol=tol)
        )
        df_filtered = df.loc[mask, ["shear_rate", "mean_contact_number"]].copy()
        if not df_filtered.empty:
            df_filtered = df_filtered.sort_values("shear_rate")
            out[β] = df_filtered.reset_index(drop=True)
        else:
            out[β] = None
    return out

data_ac = load_filtered_df(df_all, beta_values, phi_ac)
data_bd = load_filtered_df(df_all, beta_values, phi_bd)

# ---------------------------
# Marker & color settings
# ---------------------------
marker_styles = ['^', '>', 'o', 's', 'D', 'H']
colors = [
    '#1b9e77',  # dark teal
    '#d95f02',  # dark orange
    '#7570b3',  # dark purple
    '#e7298a',  # dark magenta
    '#66a61e',  # dark green
    '#e6ab02',  # dark yellow
]

# ---------------------------
# Plot routine for mean contact
# ---------------------------
def plot_mean_contact(ax, data_dict, betas):
    """
    Plots ⟨Z⟩ vs shear_rate for each β in betas.
    Expects each DataFrame to have columns 'shear_rate' and 'mean_contact_number'.
    """
    ax.tick_params(labelsize=labelsize)
    # dummy scatters for legend
    for i, β in enumerate(betas):
        ax.scatter([], [], label=rf'${β:.2f}$',
                   marker=marker_styles[i],
                   edgecolor=colors[i], facecolor=colors[i],
                   s=point_size, linewidths=1.0)
    # data points
    for i, β in enumerate(betas):
        df = data_dict[β]
        if df is None:
            continue
        sr = df['shear_rate']
        z  = df['mean_contact_number']
        mk, col = marker_styles[i], colors[i]
        ax.scatter(sr, z,
                   marker=mk, edgecolor=col, facecolor=col,
                   s=point_size, linewidths=1.0, alpha=0.9)
    ax.set_xscale('log')
    ax.set_xlabel(r"$\dot\gamma$", fontsize=fontsize+2)
    ax.set_ylabel(r"$\langle Z\rangle$", fontsize=fontsize+2)
    ax.grid(False)
    ax.legend(
        loc='upper right',
        fontsize=fontsize-6,
        title=r'$\beta$',
        title_fontsize=labelsize,
        frameon=False,
        ncol=2,
        columnspacing=0.2,
        labelspacing=0.25,
        handletextpad=-0.2
    )

# ---------------------------
# Build figure & panels
# ---------------------------
fig = plt.figure(figsize=(10,5))
ax1 = plt.subplot2grid((1,2),(0,0))
ax2 = plt.subplot2grid((1,2),(0,1))
fig.subplots_adjust(left=0.10, right=0.98,
                    bottom=0.12, top=0.93,
                    wspace=0.30, hspace=0.30)

# define axis limits (adjust if needed)
x_limits        = [5.0e-7, 1.5e-2]
y_limits_z      = None  # let matplotlib auto‐scale, or set e.g. [0, 20]

# Panel (a): ⟨Z⟩ vs shear_rate at φ = 0.68
plot_mean_contact(ax1, data_ac, beta_values)
ax1.set_xlim(x_limits)
if y_limits_z:
    ax1.set_ylim(y_limits_z)
ax1.text(-0.15, 1.025, r"$\textbf{a}$", transform=ax1.transAxes,
         fontsize=fontsize, fontweight='bold')
ax1.text(0.05, 0.90, rf"$\phi={phi_ac:.2f}$", transform=ax1.transAxes,
         fontsize=fontsize-2)

# Panel (b): ⟨Z⟩ vs shear_rate at φ = 0.69
plot_mean_contact(ax2, data_bd, beta_values)
ax2.set_xlim(x_limits)
if y_limits_z:
    ax2.set_ylim(y_limits_z)
ax2.text(-0.15, 1.025, r"$\textbf{b}$", transform=ax2.transAxes,
         fontsize=fontsize, fontweight='bold')
ax2.text(0.05, 0.90, rf"$\phi={phi_bd:.2f}$", transform=ax2.transAxes,
         fontsize=fontsize-2)

plt.show()

# save to files
fig.savefig('mean_contact_phi_beta.pdf', dpi=600)
fig.savefig('mean_contact_phi_beta.png', dpi=600)
