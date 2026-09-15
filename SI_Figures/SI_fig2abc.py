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
plt.rcParams['text.usetex'] = True
plt.rcParams['font.family'] = 'Helvetica'
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
fontsize = 20
labelsize = 16
point_size = 50

# ---------------------------
# Parameters
# ---------------------------
pdf_dir = "../Fixed_phi/shear_stress_pdfs"
selected_alphas = [0.1, 0.2, 0.4, 0.6, 0.8, 0.9]  # For panels b & d
selected_betas = [0.50, 0.54, 0.96, 2.00, 1.86, 1.04]      # For panels b & d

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

data_skew = {}
data_kurt = {}

alpha_set = set()
beta_set = set()

for fn in all_files:
    match = pattern.search(fn)
    if match:
        alpha = float(match.group(1))
        beta = float(match.group(2))
        alpha_set.add(alpha)
        beta_set.add(beta)
        sk, ku = abs_pdf_moments(fn)
        data_skew[(alpha, beta)] = sk
        data_kurt[(alpha, beta)] = ku

alpha_list = sorted(alpha_set)
beta_list = sorted(beta_set)

# ---------------------------
# Style settings
# ---------------------------
markers = ['o', 's', 'D', '^', 'v', 'H']
style_alpha = {
    a: {'marker': markers[i % len(markers)], 'color': f'C{i % 10}'}
    for i, a in enumerate(alpha_list)
}

marker_beta = markers
beta_colors = {b: f"C{i}" for i, b in enumerate(selected_betas)}

# ---------------------------
# Plot figure
# ---------------------------
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
(ax1, ax2, ax3) = axes
fig.subplots_adjust(left=0.075, right=0.975, bottom=0.18, top=0.92, hspace=0.35, wspace=0.35)

# Panel (a): skewness vs beta for fixed alphas
if beta_list:
    ax1.set_xscale('log')
    beta_ticks = np.arange(min(beta_list), max(beta_list)+0.01, 0.1)
    label_pos = [0.5, 1.0, 2.0]
    beta_labels = [rf"${x:.1f}$" if any(np.isclose(x, p) for p in label_pos) else '' for x in beta_ticks]
    ax1.set_xticks(beta_ticks)
    ax1.set_xticklabels(beta_labels, fontsize=labelsize)

    for alpha in selected_alphas:
        skews = [data_skew.get((alpha, beta), np.nan) for beta in beta_list]
        sty = style_alpha[alpha]
        ax1.plot(beta_list, skews, '-', color=sty['color'])
        ax1.scatter(beta_list, skews, marker=sty['marker'], facecolors=sty['color'], edgecolors='black', s=point_size, label=rf"${alpha:.2f}$")
ax1.yaxis.set_minor_locator(AutoMinorLocator(5))
ax1.set_xlabel(r"$\beta = R_p / R_a$", fontsize=fontsize)
ax1.set_ylabel(r"$\mathcal{S}_{\sigma} (\dot{\gamma}=10^{-6})$", fontsize=fontsize)
ax1.legend(title=r"$\alpha=N_a/N$", 
           fontsize=labelsize, 
           title_fontsize=labelsize, 
           frameon=False, 
           loc='upper left', 
           ncol=2,
           labelspacing=0.1,
           handletextpad=-0.1,
           columnspacing=0.2)
ax1.text(-0.15, 1.02, r"$\textbf{a}$", transform=ax1.transAxes,
         fontsize=fontsize, fontweight='bold')
ax1.tick_params(axis='y',labelsize=labelsize, direction='in',
                   which='both', top=False, right=False)

# Define styles for each β manually
beta_styles = {
    0.50: {'marker': '^',  'color': 'C9'},
    2.00: {'marker': '^',  'color': 'C9'},
    0.54: {'marker': 's',  'color': 'C7'},
    1.86: {'marker': 's',  'color': 'C7'},
    0.96: {'marker': 'o',  'color': 'C8'},
    1.04: {'marker': 'o',  'color': 'C8'},
}

alpha_list = np.round(np.arange(0.1, 1.0, 0.1), 2)


# Panel (b): kurtosis vs beta
if beta_list:
    ax2.set_xscale('log')
    beta_ticks = np.arange(min(beta_list), max(beta_list)+0.01, 0.1)
    label_pos = [0.5, 1.0, 2.0]
    beta_labels = [rf"${x:.1f}$" if any(np.isclose(x, p) for p in label_pos) else '' for x in beta_ticks]
    ax2.set_xticks(beta_ticks)
    ax2.set_xticklabels(beta_labels, fontsize=labelsize)
    for alpha in selected_alphas:
        kurts = [data_kurt.get((alpha, beta), np.nan) for beta in beta_list]
        sty = style_alpha[alpha]
        ax2.plot(beta_list, kurts, '-', color=sty['color'])
        ax2.scatter(beta_list, kurts, marker=sty['marker'], facecolors=sty['color'], edgecolors='black', s=point_size, label=rf"${alpha:.2f}$")

ax2.set_xlabel(r"$\beta = R_p / R_a$", fontsize=fontsize)
ax2.set_ylabel(r"$\mathcal{K}_{\sigma} (\dot{\gamma}=10^{-6})$", fontsize=fontsize)
ax2.legend(title=r"$\alpha=N_a/N$", 
           fontsize=labelsize, 
           title_fontsize=labelsize, 
           frameon=False, 
           loc='upper left', 
           ncol=2,
           labelspacing=0.1,
           handletextpad=-0.1,
           columnspacing=0.2)
ax2.yaxis.set_minor_locator(AutoMinorLocator(5))
ax2.text(-0.15, 1.02, r"$\textbf{b}$", transform=ax2.transAxes,
         fontsize=fontsize, fontweight='bold')
ax2.tick_params(axis='y',labelsize=labelsize, direction='in',
                   which='both', top=False, right=False)



# Panel (c): kurtosis vs alpha for fixed selected betas
for i, beta in enumerate(selected_betas):
    kurts = [data_kurt.get((alpha, beta), np.nan) for alpha in alpha_list]
    sty = beta_styles.get(beta, {'marker': 'o', 'color': 'black'})
    linestyle = '--' if beta < 1.0 else '-'
    facecolor = 'none' if beta < 1.0 else sty['color']
    ax3.plot(alpha_list, kurts, linestyle, color=sty['color'])
    ax3.scatter(alpha_list, kurts, marker=sty['marker'], facecolors=facecolor, edgecolors=sty['color'], s=point_size, label=rf"${beta:.2f}$")


ax3.set_xlim(0.05, 0.95)
ax3.set_ylim(-0.4, 1.1)
ax3.set_xlabel(r"$\alpha = N_a / N$", fontsize=fontsize)
ax3.set_ylabel(r"$\mathcal{K}_{\sigma} (\dot{\gamma}=10^{-6})$", fontsize=fontsize, labelpad=-5)
ax3.legend(title=r"$\beta=R_p/R_a$", 
           fontsize=labelsize, 
           title_fontsize=labelsize, 
           frameon=False, 
           loc='center right', 
           ncol=2,
           labelspacing=0.1,
           handletextpad=-0.1,
           columnspacing=0.2,
           borderpad=-0.4)
ax3.xaxis.set_minor_locator(AutoMinorLocator(2))
ax3.yaxis.set_minor_locator(AutoMinorLocator(5))
ax3.text(-0.15, 1.02, r"$\textbf{c}$", transform=ax3.transAxes,
         fontsize=fontsize, fontweight='bold')
ax3.tick_params(axis='both',labelsize=labelsize, direction='in',
                   which='both', top=False, right=False)

ax3.xaxis.set_major_locator(FixedLocator([0.1, 0.3, 0.5, 0.7, 0.9]))

# Save and show
plt.savefig("SI_fig2abc.pdf", dpi=300)
plt.savefig("SI_fig2abc.png", dpi=300)
plt.show()