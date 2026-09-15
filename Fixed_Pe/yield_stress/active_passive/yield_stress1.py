#!/usr/bin/env python3
import os
import glob
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from matplotlib import transforms
from scipy.optimize import curve_fit
from matplotlib.lines import Line2D

# ---------------------------
# Plot settings
# ---------------------------
plt.rcParams['text.usetex']     = True
plt.rcParams['font.family']     = 'Helvetica'
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
fontsize   = 22
labelsize  = 18
base_size  = 400  # base scale for marker "area" in points^2

# ---------------------------
# Volume fractions
# ---------------------------
phi_ac, phi_bd, phi_ec, phi_fc = 0.68, 0.69, 0.70, 0.71
style = {
    phi_ac: {'marker': 'o', 'color': 'C0'},
    phi_bd: {'marker': 'o', 'color': 'C1'},
    phi_ec: {'marker': 'o', 'color': 'C2'},
    phi_fc: {'marker': 'o', 'color': 'C3'},
}

# ---------------------------
# Herschel–Bulkley model & helpers
# ---------------------------
def herschel_bulkley_model(sr, Y, k, n):
    return Y + k * sr**n

def compute_yield_stress(df):
    sr = df['shear_rate'].values
    st = df['sigma_xy_mean'].values
    idx = np.argsort(sr)
    low = st[idx][:5]
    if not np.all(np.abs(np.diff(low)/low[:-1]) < 1.35):
        return np.nan
    popt, _ = curve_fit(
        herschel_bulkley_model, sr, st,
        p0=[1e-4, 1.0, 0.5],
        bounds=([0,0,0], [np.inf, np.inf, 1])
    )
    return popt[0]

def transform_beta(b):
    return 1/b if b < 1 else b

# ---------------------------
# Load data
# ---------------------------
data_dir = 'data'
files = glob.glob(os.path.join(data_dir, "shear_stress_phi_*.csv"))

phis = sorted({float(re.search(r"phi_([0-9.]+)_", f).group(1)) for f in files})
data = {φ: {} for φ in phis}
for f in files:
    φ = float(re.search(r"phi_([0-9.]+)_", f).group(1))
    β = float(re.search(r"beta_([0-9.]+)\.csv$", f).group(1))
    data[φ][β] = pd.read_csv(f)

def list_for_phi(φ):
    bs = sorted(data[φ].keys())
    ys = [compute_yield_stress(data[φ][b]) for b in bs]
    return bs, ys

beta_ac, yield_ac = list_for_phi(phi_ac)
beta_bd, yield_bd = list_for_phi(phi_bd)
beta_ec, yield_ec = list_for_phi(phi_ec)
beta_fc, yield_fc = list_for_phi(phi_fc)

# ---------------------------
# Figure & axis styling
# ---------------------------
fig, ax = plt.subplots(figsize=(8,6))
fig.subplots_adjust(left=0.105, right=0.985, bottom=0.10, top=0.94)

ax.set_xscale('log')
ax.set_yscale('log')
ax.tick_params(labelsize=labelsize, direction='in', which='both',
               top=False, right=False)
ax.xaxis.set_minor_locator(AutoMinorLocator(2))
ax.set_ylabel(r'$\mathrm{Yield}~\mathrm{stress}(\sigma_{_Y})$', fontsize=fontsize+2, labelpad=-5)
ax.set_xlabel(r'$\mathrm{Size}~\mathrm{ratio}(\beta ~\mathrm{or}~ 1/\beta ~\mathrm{if} ~\beta<1)$', fontsize=fontsize+2, labelpad=-2)

ax.set_xlim(0.98, 2.1)
ax.set_ylim(1e-4, 2.2e-3)
ax.text(-0.15, 1.02, r"$\mathbf{a}$", transform=ax.transAxes,
        fontsize=fontsize, fontweight='bold')

# ---------------------------
# Plot doublet markers
# ---------------------------
for φ, betas, σYs in [
    (phi_ac, beta_ac, yield_ac),
    (phi_bd, beta_bd, yield_bd),
    (phi_ec, beta_ec, yield_ec),
    (phi_fc, beta_fc, yield_fc),
]:
    sty = style[φ]
    for β, σY in zip(betas, σYs):
        # x-position uses transform, sizes use original β
        x_plot   = transform_beta(β)
        beta_size = β

        # compute radii
        R_active  = 0.5 * 2**(1/3) / (1.0+beta_size**3)**(1/3)
        R_passive = beta_size * R_active

        # marker "area" arguments
        s_active  = base_size * R_active
        s_passive = base_size * R_passive

        # convert "area" to radii in points
        r_act_pts = np.sqrt(s_active/np.pi)
        r_pas_pts = np.sqrt(s_passive/np.pi)

        # offsets in inches
        dx_active =  r_act_pts / 72
        dx_passive = -r_pas_pts / 72

        # draw passive (hollow) circle to left
        off_pas = transforms.ScaledTranslation(dx_passive, 0, fig.dpi_scale_trans)
        ax.scatter(
            x_plot, σY,
            s=s_passive,
            marker=sty['marker'],
            facecolors='none',
            edgecolors=sty['color'],
            linewidths=1.2,
            alpha=1.0,
            transform=ax.transData + off_pas
        )

        # draw active (filled) circle to right
        off_act = transforms.ScaledTranslation(dx_active, 0, fig.dpi_scale_trans)
        ax.scatter(
            x_plot, σY,
            s=s_active,
            marker=sty['marker'],
            facecolors=sty['color'],
            edgecolors='black',
            linewidths=0.8,
            alpha=1.0,
            transform=ax.transData + off_act
        )

# ---------------------------
# Legend & reference lines
# ---------------------------
ax.legend(
    title=r"$\mathrm{Density}(\phi)$", fontsize=fontsize, title_fontsize=fontsize,
    loc='lower right', bbox_to_anchor=(0.20, 0.010),
    frameon=False, handletextpad=-0.1
)

for βm, y_m, col in [(1.29,2e-4,'C0'), (1.49,3.5e-4,'C1'),
                     (1.86,1.85e-4,'C2'), (0.62,1.85e-4,'C0')]:
    ax.vlines(transform_beta(βm), 1e-5, y_m,
              linestyle='--', linewidth=2.5,
              color=col, alpha=0.8)

ticks = np.arange(1.0, 2.1, 0.1)
ax.set_xticks(ticks)
ax.set_xticklabels([f"${t:.1f}$" for t in ticks], fontsize=labelsize)


# ---------------------------
# Phi legend (colors)
# ---------------------------
phi_handles = [
    Line2D([], [], marker=style[p]['marker'], linestyle='None',
           markerfacecolor=style[p]['color'], markeredgecolor='black',
           markersize=12, label=fr"${p:.2f}$")
    for p in style
]
legend_phi = ax.legend(handles=phi_handles,
                       title=r"$\mathrm{Density}(\phi)$", fontsize=labelsize, title_fontsize=fontsize,
                       loc='lower left', frameon=False, handletextpad=0.15)
ax.add_artist(legend_phi)


# ---------------------------
# Active/Passive legend
# ---------------------------
passive_handle = Line2D([], [], marker='o', linestyle='None', markerfacecolor='none', markeredgecolor='black', markersize=12, label='$\mathrm{Passive}$')
active_handle  = Line2D([], [], marker='o', linestyle='None', markerfacecolor='black', markeredgecolor='black', markersize=12, label='$\mathrm{Active}$')
legend2 = ax.legend(handles=[passive_handle, active_handle], loc='upper right', frameon=False, fontsize=labelsize)
ax.add_artist(legend2)

ax.text(-0.05, 1.02, r"$\textbf{e}$", transform=ax.transAxes,
         fontsize=fontsize+2, fontweight='bold')


# ---------------------------
# Save & show
# ---------------------------
plt.savefig('yield_stress_beta.pdf', dpi=600)
plt.savefig('yield_stress_beta.png', dpi=600)
plt.show()
