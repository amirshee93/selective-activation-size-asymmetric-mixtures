#!/usr/bin/env python3
import os
import re
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, AutoMinorLocator, LogLocator
from scipy.optimize import curve_fit

# ---------------------------
# Plot settings
# ---------------------------
plt.rcParams['text.usetex']     = True
plt.rcParams['font.family']     = 'Helvetica'
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
fontsize   = 20
labelsize  = 16
point_size = 50

# ---------------------------
# Parameters
# ---------------------------
phi_list    = [0.68, 0.69, 0.70, 0.71]
beta_values = [0.5, 0.54, 0.96, 2.0, 1.86, 1.04]

# styling for panel (a): skewness vs β
style_phi = {
    0.68: {'marker': 'o', 'color': 'C6'},
    0.69: {'marker': 's', 'color': 'C7'},
    0.70: {'marker': 'D', 'color': 'C8'},
    0.71: {'marker': '^', 'color': 'C9'},
}

# styling for panel (b): skewness vs φ
marker_beta = ['D','^','o','s','v','H']
beta_colors = {
    0.5 : "#801214",
    0.54: "#073051",
    0.96: "#11550e",
    2.0 : "#50135a",
    1.86: "#7e4b18",
    1.04: "#727244",
}

# ---------------------------
# Data directories & shear rate
# ---------------------------
data_dir_active  = "../Fixed_Pe/shear_stress_fluctuations/active_passive/data"
data_dir_passive = "../Fixed_Pe/shear_stress_fluctuations/passive/data"
target_sr = 1e-6

# ---------------------------
# Helper: read skewness at target_sr from CSV
# ---------------------------
def read_skewness(fn):
    with open(fn, newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        i_sr = header.index("Shear Rate")
        i_sk = header.index("Skewness")
        for row in reader:
            try:
                sr = float(row[i_sr])
            except ValueError:
                continue
            if np.isclose(sr, target_sr, atol=1e-12):
                try:
                    return float(row[i_sk])
                except ValueError:
                    return np.nan
    return np.nan

# ---------------------------
# New helper: read kurtosis at target_sr from CSV
# ---------------------------
def read_kurtosis(fn):
    with open(fn, newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        i_sr = header.index("Shear Rate")
        i_ku = header.index("Kurtosis")
        for row in reader:
            try:
                sr = float(row[i_sr])
            except ValueError:
                continue
            if np.isclose(sr, target_sr, atol=1e-12):
                try:
                    return float(row[i_ku])
                except ValueError:
                    return np.nan
    return np.nan


# ---------------------------
# Discover all β and all φ from filenames
# ---------------------------
beta_pattern = re.compile(r"stats_phi_[0-9]+\.[0-9]+_size_([0-9]+\.[0-9]+)\.csv")
phi_pattern  = re.compile(r"stats_phi_([0-9]+\.[0-9]+)_size_[0-9]+\.[0-9]+\.csv")

beta_list_all = sorted({
    float(m.group(1))
    for fn in os.listdir(data_dir_active)
    if (m := beta_pattern.search(fn))
})
phi_list_all = sorted({
    float(m.group(1))
    for fn in os.listdir(data_dir_active)
    if (m := phi_pattern.search(fn))
})

# ---------------------------
# Axis styling for log‐x panel
# ---------------------------
def style_axis_logx(ax):
    ax.set_xscale('log')
    ax.tick_params(axis='both', labelsize=labelsize, direction='in', which='both')
    # use LogLocator for minor ticks on log scale
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))

# ---------------------------
# Build figure & four panels
# ---------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
(ax1, ax2), (ax3, ax4) = axes
fig.subplots_adjust(left=0.075, right=0.975,
                    bottom=0.08, top=0.95, hspace=0.35, wspace=0.35)

# Panel (a): skewness vs β at φ in phi_list
style_axis_logx(ax1)
beta_ticks      = np.arange(min(beta_list_all), max(beta_list_all)+0.01, 0.1)
label_positions = [0.5, 1.0, 2.0]
beta_labels     = [
    rf'${x:.1f}$' if any(np.isclose(x, pos, atol=1e-6) for pos in label_positions)
    else ''
    for x in beta_ticks
]
ax1.xaxis.set_major_locator(FixedLocator(beta_ticks))
ax1.set_xticklabels(beta_labels, fontsize=labelsize)
# <-- removed AutoMinorLocator on log axis

for φ in phi_list:
    # active
    skew_act = [
        read_skewness(os.path.join(data_dir_active,
            f"stats_phi_{φ:.2f}_size_{β:.2f}.csv"))
        if os.path.isfile(os.path.join(data_dir_active,
            f"stats_phi_{φ:.2f}_size_{β:.2f}.csv"))
        else np.nan
        for β in beta_list_all
    ]
    # passive
    skew_pas = [
        read_skewness(os.path.join(data_dir_passive,
            f"stats_phi_{φ:.2f}_size_{β:.2f}.csv"))
        if os.path.isfile(os.path.join(data_dir_passive,
            f"stats_phi_{φ:.2f}_size_{β:.2f}.csv"))
        else np.nan
        for β in beta_list_all
    ]
    sty = style_phi[φ]
    # active: solid + filled
    ax1.plot(beta_list_all, skew_act, '-', color=sty['color'], lw=1)
    ax1.scatter(beta_list_all, skew_act,
                marker=sty['marker'],
                edgecolors=sty['color'], facecolors=sty['color'],
                s=point_size, lw=1, label=rf"${φ:.2f}$")
    # passive: dashed + open
    ax1.plot(beta_list_all, skew_pas, '--', color=sty['color'], lw=1)
    ax1.scatter(beta_list_all, skew_pas,
                marker=sty['marker'],
                edgecolors=sty['color'], facecolors='none',
                s=point_size, lw=1)

ax1.set_xlim(min(beta_list_all)*0.9, max(beta_list_all)*1.1)
ax1.set_ylim(-0.3, 1.15)
ax1.set_xlabel(r'$\beta = R_p / R_a$',   fontsize=fontsize+2)
ax1.set_ylabel(r'$\mathcal{S}_{\sigma}(\dot{\gamma}=10^{-6})$', fontsize=fontsize+2, labelpad=-5)
ax1.text(-0.15, 1.02, r"$\textbf{a}$", transform=ax1.transAxes,
         fontsize=fontsize, fontweight='bold')
ax1.legend(title=r'$\phi$', fontsize=labelsize,
           title_fontsize=labelsize, loc='upper center',
           frameon=False, ncol=2,
           labelspacing=0.1,
           handletextpad=-0.1,
           columnspacing=0.2)

# Panel (b): skewness vs φ at β in beta_values
ax2.set_xscale('linear')
ax2.set_yscale('linear')
# only major ticks at 0.65 and 0.70
ax2.xaxis.set_major_locator(FixedLocator([0.65, 0.70]))
ax2.set_xticklabels([r"$0.65$", r"$0.70$"], fontsize=labelsize)
ax2.xaxis.set_minor_locator(AutoMinorLocator(5))
ax2.tick_params(axis='y', which='major', labelsize=labelsize)

for i, β in enumerate(beta_values):
    # active
    skew_act = [
        read_skewness(os.path.join(data_dir_active,
            f"stats_phi_{φ:.2f}_size_{β:.2f}.csv"))
        if os.path.isfile(os.path.join(data_dir_active,
            f"stats_phi_{φ:.2f}_size_{β:.2f}.csv"))
        else np.nan
        for φ in phi_list_all
    ]
    # passive
    skew_pas = [
        read_skewness(os.path.join(data_dir_passive,
            f"stats_phi_{φ:.2f}_size_{β:.2f}.csv"))
        if os.path.isfile(os.path.join(data_dir_passive,
            f"stats_phi_{φ:.2f}_size_{β:.2f}.csv"))
        else np.nan
        for φ in phi_list_all
    ]
    color  = beta_colors[β]
    marker = marker_beta[i % len(marker_beta)]
    # active: solid + filled
    ax2.plot(phi_list_all, skew_act, '-', color=color, lw=2, alpha=0.9)
    ax2.scatter(phi_list_all, skew_act,
                marker=marker,
                edgecolors=color, facecolors=color,
                s=point_size, lw=1, label=rf"${β:.2f}$")
    # passive: dashed + open
    ax2.plot(phi_list_all, skew_pas, '--', color=color, lw=2, alpha=0.9)
    ax2.scatter(phi_list_all, skew_pas,
                marker=marker,
                edgecolors=color, facecolors='none',
                s=point_size, lw=1)

ax2.set_xlim(0.62, 0.72)
ax2.set_ylim(-0.75, 1.15)
ax2.set_xlabel(r'$\phi$',                  fontsize=fontsize+2)
ax2.set_ylabel(r'$\mathcal{S}_{\sigma}(\dot{\gamma}=10^{-6})$', fontsize=fontsize+2)
ax2.text(-0.15, 1.02, r"$\textbf{b}$", transform=ax2.transAxes,
         fontsize=fontsize, fontweight='bold')
ax2.legend(title=r'$\beta$', fontsize=labelsize,
           title_fontsize=labelsize, loc='lower left',
           frameon=False, ncol=2,
           labelspacing=0.1,
           handletextpad=-0.1,
           columnspacing=0.2)


# — Panels (c): kurtosis vs β at φ in phi_list —
style_axis_logx(ax3)
ax3.xaxis.set_major_locator(FixedLocator(beta_ticks))
ax3.set_xticklabels(beta_labels, fontsize=labelsize)
for φ in phi_list:
    kurt_act = [
        read_kurtosis(os.path.join(data_dir_active,
            f"stats_phi_{φ:.2f}_size_{β:.2f}.csv")) - 3.0
        if os.path.isfile(os.path.join(data_dir_active,
            f"stats_phi_{φ:.2f}_size_{β:.2f}.csv")) 
        else np.nan
        for β in beta_list_all
    ]
    kurt_pas = [
        read_kurtosis(os.path.join(data_dir_passive,
            f"stats_phi_{φ:.2f}_size_{β:.2f}.csv")) - 3.0
        if os.path.isfile(os.path.join(data_dir_passive,
            f"stats_phi_{φ:.2f}_size_{β:.2f}.csv"))
        else np.nan
        for β in beta_list_all
    ]
    sty = style_phi[φ]
    ax3.plot(beta_list_all, kurt_act, '-',  color=sty['color'], lw=1)
    ax3.scatter(beta_list_all, kurt_act,
                marker=sty['marker'], edgecolors=sty['color'],
                facecolors=sty['color'], s=point_size, lw=1, label=rf"${φ:.2f}$")
    ax3.plot(beta_list_all, kurt_pas, '--', color=sty['color'], lw=1)
    ax3.scatter(beta_list_all, kurt_pas,
                marker=sty['marker'], edgecolors=sty['color'],
                facecolors='none', s=point_size, lw=1)

ax3.set_xlim(min(beta_list_all)*0.9, max(beta_list_all)*1.1)
ax3.set_ylim(None, None)  # adjust as needed
ax3.set_xlabel(r'$\beta = R_p / R_a$',   fontsize=fontsize+2)
ax3.set_ylabel(r'$\mathcal{K}_{\sigma}(\dot{\gamma}=10^{-6})$', fontsize=fontsize+2)
ax3.text(-0.15, 1.02, r"$\textbf{c}$", transform=ax3.transAxes,
         fontsize=fontsize, fontweight='bold')
ax3.legend(title=r'$\phi$', fontsize=labelsize,
           title_fontsize=labelsize, loc='upper center',
           frameon=False, ncol=2,
           labelspacing=0.1,
           handletextpad=-0.1,
           columnspacing=0.2)

# — Panels (d): kurtosis vs φ at β in beta_values —
ax4.set_xscale('linear')
ax4.set_yscale('linear')
ax4.xaxis.set_major_locator(FixedLocator([0.65, 0.70]))
ax4.set_xticklabels([r"$0.65$", r"$0.70$"], fontsize=labelsize)
ax4.xaxis.set_minor_locator(AutoMinorLocator(5))
ax4.tick_params(axis='y', which='major', labelsize=labelsize)

for i, β in enumerate(beta_values):
    kurt_act = [
        read_kurtosis(os.path.join(data_dir_active,
            f"stats_phi_{φ:.2f}_size_{β:.2f}.csv")) - 3.0
        if os.path.isfile(os.path.join(data_dir_active,
            f"stats_phi_{φ:.2f}_size_{β:.2f}.csv"))
        else np.nan
        for φ in phi_list_all
    ]
    kurt_pas = [
        read_kurtosis(os.path.join(data_dir_passive,
            f"stats_phi_{φ:.2f}_size_{β:.2f}.csv")) - 3.0
        if os.path.isfile(os.path.join(data_dir_passive,
            f"stats_phi_{φ:.2f}_size_{β:.2f}.csv"))
        else np.nan
        for φ in phi_list_all
    ]
    color  = beta_colors[β]
    marker = marker_beta[i % len(marker_beta)]
    ax4.plot(phi_list_all, kurt_act, '-',  color=color, lw=2, alpha=0.9)
    ax4.scatter(phi_list_all, kurt_act,
                marker=marker, edgecolors=color,
                facecolors=color, s=point_size, lw=1, label=rf"${β:.2f}$")
    ax4.plot(phi_list_all, kurt_pas, '--', color=color, lw=2, alpha=0.9)
    ax4.scatter(phi_list_all, kurt_pas,
                marker=marker, edgecolors=color,
                facecolors='none', s=point_size, lw=1)

ax4.set_xlim(0.62, 0.72)
ax4.set_ylim(-1.25, 1.15)  # adjust as needed
ax4.set_xlabel(r'$\phi$',                  fontsize=fontsize+2)
ax4.set_ylabel(r'$\mathcal{K}_{\sigma}(\dot{\gamma}=10^{-6})$', fontsize=fontsize+2)
ax4.text(-0.15, 1.02, r"$\textbf{d}$", transform=ax4.transAxes,
         fontsize=fontsize, fontweight='bold')
ax4.legend(title=r'$\beta$', fontsize=labelsize,
           title_fontsize=labelsize, loc='lower left',
           frameon=False, ncol=2,
           labelspacing=0.1,
           handletextpad=-0.1,
           columnspacing=0.2)

# Save & show
plt.savefig('SI_fig7abcd.pdf', dpi=300)
plt.savefig('SI_fig7abcd.png', dpi=300)
plt.show()
