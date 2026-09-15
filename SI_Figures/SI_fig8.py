#!/usr/bin/env python3
import os
import glob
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
beta_values = [0.5, 0.54, 0.96, 2.0, 1.86, 1.04]
phi_ac = 0.68  # panel (a)
phi_bd = 0.69  # panel (b)
phi_ec = 0.70  # additional φ
phi_fc = 0.71  # additional φ

# ---------------------------
# Styling per φ for scatter (panel a)
# ---------------------------
style = {
    phi_ac: {'marker': 'o', 'color': 'C6'},
    phi_bd: {'marker': 's', 'color': 'C7'},
    phi_ec: {'marker': 'D', 'color': 'C8'},
    phi_fc: {'marker': '^', 'color': 'C9'},
}

# ---------------------------
# Herschel–Bulkley model & fitting
# ---------------------------
def herschel_bulkley_model(sr, sigma_Y, k, n):
    return sigma_Y + k * sr**n

def compute_yield_stress(sr, st, max_rel_error=0.25):
    popt, pcov = curve_fit(
        herschel_bulkley_model,
        sr, st,
        p0=[1e-4, 1.0, 0.5],
        bounds=([0, 0, 0], [np.inf, np.inf, 1])
    )
    sigma_Y, k, n = popt
    sigma_Y_err = np.sqrt(np.diag(pcov))[0]
    return sigma_Y if (sigma_Y > 0 and sigma_Y_err/sigma_Y < max_rel_error) else np.nan

# ---------------------------
# CSV loader (no pandas)
# ---------------------------
def load1_csv_arrays(fn):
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


def load2_csv_arrays(fn):
    with open(fn, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        i_sr = header.index('gamma_dot')
        i_sy = header.index('shear_stress')
        sr_list, sy_list = [], []
        for row in reader:
            if not row or row[0].startswith('#'):
                continue
            sr_list.append(float(row[i_sr]))
            sy_list.append(float(row[i_sy]))
    return np.array(sr_list), np.array(sy_list)

# ---------------------------
# Data discovery & loading
# ---------------------------
# Active data loader
def load1_data(data_dir):
    files = glob.glob(os.path.join(data_dir, 'shear_stress_phi_*.csv'))
    phi_vals = sorted({float(re.search(r'phi_([0-9]+(?:\.[0-9]+)?)_', f).group(1)) for f in files})
    data = {φ: {} for φ in phi_vals}
    for f in files:
        mφ = re.search(r'phi_([0-9]+(?:\.[0-9]+)?)_', f)
        mβ = re.search(r'beta_([0-9]+(?:\.[0-9]+)?)\.csv$', f)
        if mφ and mβ:
            φ = float(mφ.group(1)); β = float(mβ.group(1))
            data[φ][β] = load1_csv_arrays(f)
    return data, phi_vals

# Passive data loader
def load2_data(data_dir):
    files = glob.glob(os.path.join(data_dir, 'shear_stress_phi_*.csv'))
    phi_vals = sorted({float(re.search(r'phi_([0-9]+(?:\.[0-9]+)?)_', f).group(1)) for f in files})
    data = {φ: {} for φ in phi_vals}
    for f in files:
        mφ = re.search(r'phi_([0-9]+(?:\.[0-9]+)?)_', f)
        mβ = re.search(r'beta_([0-9]+(?:\.[0-9]+)?)\.csv$', f)
        if mφ and mβ:
            φ = float(mφ.group(1)); β = float(mβ.group(1))
            data[φ][β] = load2_csv_arrays(f)
    return data, phi_vals

# Directories
base_dir = '../Fixed_Pe/yield_stress'
active_dir = os.path.join(base_dir, 'active_passive', 'data')
passive_dir = os.path.join(base_dir, 'passive', 'data')

# Load
active_data, phi_list = load1_data(active_dir)
passive_data, _        = load2_data(passive_dir)

# ---------------------------
# Helper to compute lists
# ---------------------------
def list_for_phi(data_dict, phi_val):
    betas = sorted(data_dict.get(phi_val, {}).keys())
    ys = [compute_yield_stress(*data_dict[phi_val][b]) for b in betas]
    return betas, ys

# ---------------------------
# Axis styling
# ---------------------------
def style_axis(ax):
    ax.set_xscale('log')
    ax.tick_params(axis='both', labelsize=labelsize, direction='in', which='both')
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))

# ---------------------------
# Build figure & panels
# ---------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
fig.subplots_adjust(left=0.075, right=0.975, bottom=0.12, top=0.92, wspace=0.35, hspace=0.0)

# Panel (a)
style_axis(ax1)
# custom beta ticks
beta_ticks = np.arange(0.5, 2.01, 0.1)
label_positions = [0.5, 1.0, 2.0]
beta_labels = [rf'${x:.1f}$' if any(np.isclose(x, pos, atol=1e-6) for pos in label_positions) else '' for x in beta_ticks]
ax1.xaxis.set_major_locator(FixedLocator(beta_ticks))
ax1.set_xticklabels(beta_labels, fontsize=labelsize)
for φ in [phi_ac, phi_bd, phi_ec, phi_fc]:
    sty = style[φ]
    βa, σYa = list_for_phi(active_data, φ)
    βp, σYp = list_for_phi(passive_data, φ)
    ax1.plot(βa, σYa, '-', color=sty['color'], lw=1)
    ax1.scatter(βa, σYa,
                marker=sty['marker'], edgecolors=sty['color'], facecolors=sty['color'],
                s=point_size, lw=1,
                label=rf"${φ:.2f}$")
    ax1.plot(βp, σYp, '--', color=sty['color'], lw=1)
    ax1.scatter(βp, σYp,
                marker=sty['marker'], edgecolors=sty['color'], facecolors='none',
                s=point_size, lw=1)
ax1.set_ylabel(r'$\sigma_{Y}$', fontsize=fontsize+2)
ax1.set_yscale('log')
ax1.set_xlabel(r'$\beta = R_p / R_a$', fontsize=fontsize+2)
ax1.text(-0.15, 1.02, r"$\textbf{a}$", transform=ax1.transAxes, fontsize=fontsize, fontweight='bold')
ax1.set_xlim(0.48, 2.1)
ax1.set_ylim(1e-4, 2.2e-3)
ax1.legend(fontsize=labelsize, 
           title=r'$\phi$', 
           title_fontsize=labelsize, 
           loc='lower right', 
           frameon=False, 
           ncol=2,
           labelspacing=0.1,
           handletextpad=-0.1,
           columnspacing=0.2)



# Panel (b)
ax2.set_xscale('linear')
ax2.xaxis.set_major_locator(FixedLocator(phi_list))
ax2.xaxis.set_minor_locator(AutoMinorLocator(5))
ax2.set_xticklabels([f"${val:.2f}$" for val in phi_list], fontsize=labelsize)
ax2.set_yscale('log')
ax2.set_xlabel(r'$\phi$', fontsize=fontsize+2)
ax2.set_ylabel(r'$\sigma_{Y}$', fontsize=fontsize+2)
ax2.text(-0.15, 1.02, r"$\textbf{b}$", transform=ax2.transAxes, fontsize=fontsize, fontweight='bold')
ax2.set_xlim(0.645, 0.725)
ax2.set_xticks([0.65, 0.70])
ax2.set_xticklabels([r"$0.65$", r"$0.70$"], fontsize=labelsize)
ax2.set_ylim(1e-4, 2.5e-3)

beta_colors = {
    0.5 : "#801214",  # red
    0.54: "#073051",  # blue
    0.96: "#11550e",  # green
    2.0 : "#50135a",  # purple
    1.86: "#7e4b18",  # orange
    1.04: "#727244",  # yellow
}


for i, β in enumerate(beta_values):
    color = beta_colors[β]
    sigY_a = [compute_yield_stress(*active_data[φ].get(β, ([], []))) for φ in phi_list]
    sigY_p = [compute_yield_stress(*passive_data[φ].get(β, ([], []))) for φ in phi_list]
    mstyle = ['D','^','o','s','v','H'][i]
    # active curve + points
    ax2.plot(phi_list, sigY_a, '-', color=color, lw=2, alpha=0.9)
    ax2.scatter(phi_list, sigY_a,
                marker=mstyle, edgecolors=color, facecolors=color,
                s=point_size, lw=1,
                label=rf"${β:.2f}$")
    # passive curve + hollow points
    ax2.plot(phi_list, sigY_p, '--', color=color, lw=2, alpha=0.9)
    ax2.scatter(phi_list, sigY_p,
                marker=mstyle, edgecolors=color, facecolors='none',
                s=point_size, lw=1)
ax2.legend(fontsize=labelsize, 
           title=r'$\beta$', 
           title_fontsize=labelsize, 
           loc='upper left', 
           frameon=False, 
           ncol=2,
           labelspacing=0.1,
           handletextpad=-0.1,
           columnspacing=0.2)
ax2.tick_params(axis='both', 
                labelsize=labelsize)

# Save and show
plt.savefig('SI_fig8.pdf', dpi=300)
plt.savefig('SI_fig8.png', dpi=300)
plt.show()
