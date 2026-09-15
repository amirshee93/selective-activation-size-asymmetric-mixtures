#!/usr/bin/env python3
import os
import glob
import re
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, AutoMinorLocator, LogLocator
import sys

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
# Parameters
# ---------------------------
pdf_dir = "../Fixed_phi/shear_stress_pdfs"

def abs_pdf_moments(path):
    data = np.genfromtxt(path, delimiter=',', names=True)
    x, y = np.asarray(data['sigma_xy'], float), np.asarray(data['pdf'], float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 8:
        return np.nan, np.nan
    s = np.linspace(0.0, float(np.nanmax(np.abs(x))), 4000)
    p = np.interp(s, x, y, left=0.0, right=0.0) + np.interp(-s, x, y, left=0.0, right=0.0)
    trap = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
    mass = trap(p, s)
    if not np.isfinite(mass) or mass <= 0:
        return np.nan, np.nan
    w = p / mass
    mu = trap(s * w, s)
    c2 = trap((s - mu) ** 2 * w, s)
    if not np.isfinite(c2) or c2 <= 0:
        return np.nan, np.nan
    c3 = trap((s - mu) ** 3 * w, s)
    c4 = trap((s - mu) ** 4 * w, s)
    return float(c3 / c2**1.5), float(c4 / c2**2 - 3.0)

all_files = glob.glob(os.path.join(pdf_dir, "phi_nr_*_sr_1.0e-06.csv"))
pattern = re.compile(r"nr_([0-9]+(?:\.[0-9]+)?)_size_([0-9]+(?:\.[0-9]+)?)")
if not all_files:
    sys.exit(f"No files found in {pdf_dir}. Check path or filenames.")

alpha_set = set()
beta_set = set()
data_skew = {}
data_kurt = {}
for fn in all_files:
    m = pattern.search(fn)
    if not m:
        continue
    alpha = float(m.group(1))
    beta = float(m.group(2))
    alpha_set.add(alpha)
    beta_set.add(beta)
    sk, ku = abs_pdf_moments(fn)
    data_skew[(alpha,beta)] = sk
    data_kurt[(alpha,beta)] = ku

alpha_list = sorted(alpha_set)
beta_list = sorted(beta_set)


# ---------------------------
# Build matrices for heatmaps
# ---------------------------
skew_matrix   = np.full((len(beta_list), len(alpha_list)), np.nan)
kurtosis_matrix = np.full_like(skew_matrix, np.nan)
for i, beta in enumerate(beta_list):
    for j, alpha in enumerate(alpha_list):
        skew_matrix[i,j] = data_skew.get((alpha,beta), np.nan)
        kurtosis_matrix[i,j] = data_kurt.get((alpha,beta), np.nan)

# ---------------------------
# Compute bin edges for alpha (linear) and beta (log)
# ---------------------------
alpha_edges = np.concatenate([
    [alpha_list[0] - 0.5*(alpha_list[1] - alpha_list[0])],
    0.5*(np.array(alpha_list[:-1]) + np.array(alpha_list[1:])),
    [alpha_list[-1] + 0.5*(alpha_list[-1] - alpha_list[-2])]
])
beta_edges = np.concatenate([
    [beta_list[0] * 0.9],
    0.5*(np.array(beta_list[:-1]) + np.array(beta_list[1:])),
    [beta_list[-1] * 1.1]
])

# ---------------------------
# Create figure with two heatmaps
# ---------------------------
fig, (ax1, ax2) = plt.subplots(1,2,figsize=(12,5))

fig.subplots_adjust(left=0.075, right=0.975, bottom=0.18, top=0.90, hspace=0.35, wspace=0.35)


# Panel a: skewness heatmap
pcm1 = ax1.pcolormesh(alpha_edges, beta_edges, skew_matrix,
                      cmap='coolwarm', shading='auto', alpha=0.8)
ax1.set_xscale('linear')
ax1.set_yscale('log')
ax1.set_xlabel(r'$\alpha = N_a/N$', fontsize=fontsize)
ax1.set_ylabel(r'$\beta = R_p/R_a$', fontsize=fontsize)
ax1.set_title(r'$\mathcal{S}_{\sigma}(\dot{\gamma}=10^{-6})$', fontsize=fontsize+2, pad=8)
ax1.text(-0.15, 1.02, r'\textbf{d}', transform=ax1.transAxes,
         fontsize=fontsize, fontweight='bold')

cbar1 = fig.colorbar(pcm1, ax=ax1, pad=0.03, shrink=0.8)
cbar1.ax.tick_params(labelsize=labelsize)


# Panel b: kurtosis heatmap
pcm2 = ax2.pcolormesh(alpha_edges, beta_edges, kurtosis_matrix,
                      cmap='coolwarm', shading='auto', alpha=0.8)
ax2.set_xscale('linear')
ax2.set_yscale('log')
ax2.set_xlabel(r'$\alpha = N_a/N$', fontsize=fontsize)
ax2.set_ylabel(r'$\beta = R_p/R_a$', fontsize=fontsize)
ax2.set_title(r'$\mathcal{K}_{\sigma}(\dot{\gamma}=10^{-6})$', fontsize=fontsize+2, pad=8)
ax2.text(-0.15, 1.02, r'\textbf{e}', transform=ax2.transAxes,
         fontsize=fontsize, fontweight='bold')

cbar2 = fig.colorbar(pcm2, ax=ax2, pad=0.03, shrink=0.8)
cbar2.ax.tick_params(labelsize=labelsize)


# ---------------------------
# Ticks customization (beta ticks & labels)
# ---------------------------
beta_ticks = np.arange(min(beta_list), max(beta_list) + 0.01, 0.1)
label_pos  = [0.5, 1.0, 2.0]
beta_labels = [rf'${x:.1f}$' if any(np.isclose(x, p) for p in label_pos) else ''
               for x in beta_ticks]
for ax in (ax1, ax2):
    ax.set_yticks(beta_ticks)
    ax.set_yticklabels(beta_labels, fontsize=labelsize)
    ax.tick_params(axis='y', which='minor', direction='in', length=2)

# X ticks: explicit alpha ticks at 0.1, 0.3, 0.5, 0.7, 0.9
alpha_ticks = [0.1, 0.3, 0.5, 0.7, 0.9]
for ax in (ax1, ax2):
    ax.set_xticks(alpha_ticks)
    ax.set_xticklabels([f'${val:.2f}$' for val in alpha_ticks],
                       fontsize=labelsize)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.xaxis.set_major_locator(FixedLocator(alpha_ticks))

# Axis limits
ax1.set_ylim(0.485, 2.10)
ax2.set_ylim(0.485, 2.10)
ax1.set_xlim(0.05, 0.95)
ax2.set_xlim(0.05, 0.95)


# 1) Overlay contour at skewness = 0.5 on the heatmap
A, B = np.meshgrid(alpha_list, beta_list)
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
    A, B, kurtosis_matrix,
    levels=[0.5],
    colors='black', linestyles='--', linewidths=1.5
)
ax2.clabel(cs2, fmt={0.5: r'$\mathcal{K}_{\sigma}=0.5$'}, fontsize=labelsize)



ax1.text(0.6, 1.8, r'$\textbf{Fluid}$',
         fontsize=labelsize, fontweight='bold',
         ha='center', va='center',
         color='black',   # or 'black' depending on colormap
         transform=ax1.transData)

ax1.text(0.5, 0.9, r'$\textbf{Glass}$',
         fontsize=labelsize, fontweight='bold',
         ha='center', va='center',
         color='black',
         transform=ax1.transData)


ax2.text(0.6, 1.8, r'$\textbf{Fluid}$',
         fontsize=labelsize, fontweight='bold',
         ha='center', va='center',
         color='black',   # or 'black' depending on colormap
         transform=ax2.transData)

ax2.text(0.5, 0.9, r'$\textbf{Glass}$',
         fontsize=labelsize, fontweight='bold',
         ha='center', va='center',
         color='black',
         transform=ax2.transData)


plt.savefig('SI_fig2de.pdf', dpi=300)
plt.savefig('SI_fig2de.png', dpi=300)
plt.show()
