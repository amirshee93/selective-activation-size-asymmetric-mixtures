#!/usr/bin/env python3
import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from matplotlib.ticker import LogLocator
from matplotlib.lines import Line2D
import warnings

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
# β and α values
# ---------------------------
beta_values  = [0.50, 0.96, 2.00]
alpha_values = [0.10, 0.50, 0.90]

# ---------------------------
# Style mapping for each β
# ---------------------------
beta_markers = {
    0.50: 'o',
    0.96: 's',
    2.00: 'D'
}
beta_colors = {
    0.50: 'darkblue',  # blue
    0.96: '#ff7f0e',  # orange
    2.00: 'darkgreen'   # green
}

# ---------------------------
# Number-ratios for rows
# ---------------------------
nr_ac, nr_bd, nr_eg = alpha_values
nrs = [nr_ac, nr_bd, nr_eg]

# ---------------------------
# Directories
# ---------------------------
shear_stress_pdfs_dir = "../Fixed_phi/shear_stress_pdfs"
shear_stress_dir      = "../Fixed_phi/shear_stress"

# ---------------------------
# Helpers
# ---------------------------
warnings.filterwarnings('ignore', category=RuntimeWarning)

def load_pdf_csv(fn):
    data = np.genfromtxt(fn, delimiter=',', names=True)
    x, y = np.asarray(data['sigma_xy'], float), np.asarray(data['pdf'], float)
    m = np.isfinite(x) & np.isfinite(y) & (y > 0)
    x, y = x[m], y[m]
    if x.size and np.nanmin(x) < 0:
        xmax = float(np.nanmax(np.abs(x)))
        lo = max(xmax * 1e-4, 1e-8)
        s = np.logspace(np.log10(lo), np.log10(xmax), 2000)
        p = np.interp(s, x, y, left=0.0, right=0.0) + np.interp(-s, x, y, left=0.0, right=0.0)
        return s, p
    m = x > 0
    return x[m], y[m]

def herschel_bulkley(sr, sigma_Y, k, n):
    return sigma_Y + k * sr**n

# Load active shear data for second row
# ------------------------------------
def load_active(data_dir, beta_list, nr_value, atol=1e-6):
    out = {β: None for β in beta_list}
    for fn in os.listdir(data_dir):
        if not fn.endswith('.csv'): continue
        parts = fn[:-4].split('_')
        try:
            nr   = float(parts[parts.index('nr')+1])
            beta = float(parts[parts.index('beta')+1])
        except (ValueError, IndexError):
            continue
        if any(np.isclose(beta, β, atol=atol) for β in beta_list) and np.isclose(nr, nr_value, atol=atol):
            data = np.genfromtxt(os.path.join(data_dir, fn), delimiter=',', names=True)
            out[beta] = data
    return out

# Active data per α
# -----------------
data_ac = load_active(shear_stress_dir, beta_values, nr_ac)
data_bd = load_active(shear_stress_dir, beta_values, nr_bd)
data_eg = load_active(shear_stress_dir, beta_values, nr_eg)

# Plotting helper for active data
# -------------------------------
def plot_active(ax, data_act, betas):
    proxies, labels_leg = [], []
    for β in betas:
        marker = beta_markers[β]
        color  = beta_colors[β]
        proxies.append(Line2D([0], [0], marker=marker, linestyle='None',
                              markerfacecolor=color, markeredgecolor=color,
                              markersize=np.sqrt(point_size)))
        labels_leg.append(rf'${β:.2f}$')
    ax.legend(proxies, labels_leg, loc='upper left', fontsize=fontsize-6,
              title=r'$\beta$', title_fontsize=labelsize, frameon=False)

    for β in betas:
        d = data_act.get(β)
        if d is None or 'shear_rate' not in d.dtype.names:
            continue
        sr = d['shear_rate']; st = d['sigma_xy_mean']
        marker = beta_markers[β]; color = beta_colors[β]
        ax.scatter(sr, st, marker=marker,
                   facecolor=color, edgecolor=color,
                   s=point_size, alpha=0.9, linewidths=1)
        # HB fit
        try:
            popt, pcov = curve_fit(herschel_bulkley, sr, st, p0=[0.1,1,0.5],
                                   bounds=([0,0,0],[np.inf,np.inf,1]))
            sigma_Y_err = np.sqrt(np.diag(pcov))[0]
            if popt[0] > 0 and sigma_Y_err < 0.2 * popt[0]:
                fit_sr = np.logspace(np.log10(sr.min()), np.log10(sr.max()), 100)
                ax.plot(fit_sr, herschel_bulkley(fit_sr, *popt), ls='-', color=color)
        except Exception:
            pass

    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel(r'$\dot\gamma$', fontsize=fontsize+2, labelpad=-5)
    ax.set_ylabel(r'$\langle\sigma_{xy}\rangle$', fontsize=fontsize+2)

# ---------------------------
# Create 2×3 figure
# ---------------------------
fig, axes = plt.subplots(2, 3, figsize=(12, 8))
fig.subplots_adjust(left=0.08, right=0.98, bottom=0.06, top=0.94,
                    hspace=0.35, wspace=0.35)
labels = ['a', 'b', 'c', 'd', 'e', 'f']

# Top row: PDFs
# ------------
for i, ax in enumerate(axes[0]):
    nr_val = alpha_values[i]
    proxies, legend_labels = [], []
    for β in beta_values:
        marker = beta_markers[β]; color = beta_colors[β]
        proxies.append(Line2D([0], [0], marker=marker, linestyle='None',
                              markerfacecolor=color, markeredgecolor=color,
                              markersize=np.sqrt(point_size)))
        legend_labels.append(rf'${β:.2f}$')
    ax.legend(proxies, legend_labels, loc='upper left', fontsize=fontsize-6,
              title=r'$\beta$', title_fontsize=labelsize, frameon=False)

    for β in beta_values:
        pattern = os.path.join(shear_stress_pdfs_dir,
                               f"phi_nr_{nr_val:.2f}_size_{β:.2f}_sr_1.0e-06.csv")
        for fn in sorted(glob.glob(pattern)):
            x, pdf = load_pdf_csv(fn)
            ax.loglog(x, pdf, linestyle='-', marker=beta_markers[β],
                      markevery=50, color=beta_colors[β], linewidth=1,
                      markersize=6, alpha=0.8)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlim(1e-5, 2.5e-3); ax.set_ylim(8e1, 6e3)
    ax.tick_params(labelsize=labelsize)
    ax.set_xlabel(r'$\sigma_{xy}$', fontsize=fontsize)
    ax.set_ylabel(r'$\mathrm{PDF}(\dot{\gamma}=10^{-6})$', fontsize=fontsize)
    ax.text(-0.15, 1.05, rf'$\textbf{{{labels[i]}}}$', transform=ax.transAxes,
            fontsize=fontsize, fontweight='bold')
    ax.text(0.65, 0.9, rf'$\alpha={nr_val:.2f}$', transform=ax.transAxes,
            fontsize=labelsize)
    ax.xaxis.set_minor_locator(LogLocator(subs=range(1, 10), numticks=12))

# Bottom row: shear stress
# ------------------------
for j, ax in enumerate(axes[1]):
    plot_active(ax, [data_ac, data_bd, data_eg][j], beta_values)
    ax.set_xlim(5e-7, 1.5e-2); ax.set_ylim(8e-5, 1e-2)
    ax.text(-0.15, 1.05, rf'$\textbf{{{labels[j+3]}}}$', transform=ax.transAxes,
            fontsize=fontsize, fontweight='bold')
    ax.text(0.65, 0.90, rf'$\alpha={nrs[j]:.2f}$', transform=ax.transAxes,
            fontsize=labelsize)
    ax.xaxis.set_minor_locator(LogLocator(subs=range(1, 10), numticks=12))
    ax.tick_params(labelsize=labelsize)

# Save & show
# -----------
fig.savefig('SI_fig1.pdf', dpi=300)
fig.savefig('SI_fig1.png', dpi=300)
plt.show()
