#!/usr/bin/env python3
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from matplotlib.ticker import LogLocator
from matplotlib.lines import Line2D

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
# β-values grouped for panels
# ---------------------------
beta_groups = [
    [0.5],   # panels a, d
    [0.96],  # panels b, e
    [2.0],   # panels c, f
]
phi_ac = 0.68   # first row
phi_bd = 0.69   # second row

# ---------------------------
# Herschel–Bulkley model
# ---------------------------
def herschel_bulkley_model(sr, sigma_Y, k, n):
    """
    Herschel–Bulkley constitutive relation:
        σ = σ_Y + k·(γ̇)^n
    """
    return sigma_Y + k * sr**n

# ---------------------------
# Load & filter CSVs by β and φ
# ---------------------------
def load_filtered(data_dir, beta_list, phi_value, atol=1e-6):
    out = {β: None for β in np.concatenate(beta_list)}
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Data directory '{data_dir}' does not exist.")
    for fn in os.listdir(data_dir):
        if not fn.endswith('.csv'):
            continue
        parts = fn[:-4].split('_')
        try:
            phi = float(parts[parts.index('phi') + 1])
            beta = float(parts[parts.index('beta') + 1])
        except (ValueError, IndexError):
            continue
        if any(np.isclose(beta, β, atol=atol) for β in np.concatenate(beta_list)) and \
           np.isclose(phi, phi_value, atol=atol):
            data = np.genfromtxt(os.path.join(data_dir, fn),
                                 delimiter=',', names=True, dtype=float)
            out[beta] = data
    return out

# ---------------------------
# Paths & Load data
# ---------------------------
shear_stress_active_dir         = "../Fixed_Pe/shear_stress/active/data"
shear_stress_active_passive_dir = "../Fixed_Pe/shear_stress/active_passive/data"
shear_stress_random_activation_dir = "../Fixed_Pe/shear_stress/random_activation/data"
shear_stress_passive_dir        = "../Fixed_Pe/shear_stress/passive/data"

data_ac  = load_filtered(shear_stress_active_passive_dir, beta_groups, phi_ac)
data_pc  = load_filtered(shear_stress_passive_dir,       beta_groups, phi_ac)
data_bd  = load_filtered(shear_stress_active_passive_dir, beta_groups, phi_bd)
data_pd  = load_filtered(shear_stress_passive_dir,       beta_groups, phi_bd)
# Active-only datasets
data_a_ac = load_filtered(shear_stress_active_dir,      beta_groups, phi_ac)
data_a_bd = load_filtered(shear_stress_active_dir,      beta_groups, phi_bd)
# Random activation datasets
data_ra_ac = load_filtered(shear_stress_random_activation_dir,      beta_groups, phi_ac)
data_ra_bd = load_filtered(shear_stress_random_activation_dir,      beta_groups, phi_bd)

# ---------------------------
# Styling & legend helper
# ---------------------------
markers = ['D', '^', 'D', '^', 'D', '^']
colors  = ['crimson', 'lightblue', 'crimson', 'lightblue', 'crimson', 'lightblue']


def plot_stress_combined(ax, data_act, data_random, data_pas, data_act_only, betas):
    ax.tick_params(labelsize=labelsize)

    # Build legend proxies
    proxies, labels = [], []
    proxies.append(Line2D([0], [0], marker='D', linestyle='-',  color='crimson', markerfacecolor='crimson', markeredgecolor='crimson', markersize=10))
    labels.append('selective activation')
    proxies.append(Line2D([0], [0], marker='o', linestyle='--',  color='black', markerfacecolor='black', markeredgecolor='black', markersize=10))
    labels.append('random activation')
    for β in betas:
        i = next(idx for idx, v in enumerate(np.concatenate(beta_groups)) if np.isclose(v, β))
        proxies.append(Line2D([0], [0], marker=markers[i], color='none', markerfacecolor=colors[i], markeredgecolor=colors[i], markersize=np.sqrt(point_size)))
        #labels.append(fr'$\beta={β:.2f}$')
    ax.legend(proxies, labels, loc='upper left', fontsize=fontsize-6, title_fontsize=labelsize, frameon=False, borderpad=0.2)

    # 1) Plot ACTIVE–PASSIVE: filled markers, solid fit
    for β in betas:
        i = next(idx for idx, v in enumerate(np.concatenate(beta_groups)) if np.isclose(v, β))
        dataAP = data_act.get(β)
        if dataAP is not None and 'shear_rate' in dataAP.dtype.names:
            sr, st = dataAP['shear_rate'], dataAP['sigma_xy_mean']
            ax.scatter(sr, st, marker='D', edgecolor='crimson', facecolor='crimson', s=point_size, linewidths=1, alpha=0.9)
            try:
                popt, pcov = curve_fit(herschel_bulkley_model, sr, st, p0=[0.1,1.0,0.5], bounds=([0,0,0],[np.inf,np.inf,1]))
                if popt[0]>0 and np.sqrt(np.diag(pcov))[0]<0.2*popt[0]:
                    fit_sr = np.logspace(np.log10(sr.min()), np.log10(sr.max()), 100)
                    fit_st = herschel_bulkley_model(fit_sr, *popt)
                    ax.plot(fit_sr, fit_st, ls='-', color='crimson')
            except RuntimeError:
                pass



    # 2) Plot ACTIVE–PASSIVE random activation: filled markers, solid fit
    for β in betas:
        i = next(idx for idx, v in enumerate(np.concatenate(beta_groups)) if np.isclose(v, β))
        dataAP = data_random.get(β)
        if dataAP is not None and 'shear_rate' in dataAP.dtype.names:
            sr, st = dataAP['shear_rate'], dataAP['sigma_xy_mean']
            ax.scatter(sr, st, marker='o', edgecolor='black', facecolor='black', s=point_size, linewidths=1, alpha=0.9)
            try:
                popt, pcov = curve_fit(herschel_bulkley_model, sr, st, p0=[0.1,1.0,0.5], bounds=([0,0,0],[np.inf,np.inf,1]))
                if popt[0]>0 and np.sqrt(np.diag(pcov))[0]<0.2*popt[0]:
                    fit_sr = np.logspace(np.log10(sr.min()), np.log10(sr.max()), 100)
                    fit_st = herschel_bulkley_model(fit_sr, *popt)
                    ax.plot(fit_sr, fit_st, ls='--', color='black')
            except RuntimeError:
                pass


    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r"$\dot\gamma$", fontsize=fontsize+2, labelpad=-2)
    ax.set_ylabel(r"$\langle\sigma_{xy}\rangle$", fontsize=fontsize+2)

# ---------------------------
# Build figure & panels (2×3)
# ---------------------------
fig, axes = plt.subplots(2, 3, figsize=(12, 8))
fig.subplots_adjust(left=0.075, right=0.975, bottom=0.08, top=0.95, wspace=0.35, hspace=0.35)
ax_list = axes.flatten()
labels  = ['a', 'b', 'c', 'd', 'e', 'f']
phis    = [phi_ac]*3 + [phi_bd]*3



for idx, ax in enumerate(ax_list):
    group         = beta_groups[idx % 3]
    data_act      = data_ac if idx < 3 else data_bd
    data_pas      = data_pc if idx < 3 else data_pd
    data_act_only = data_a_ac if idx < 3 else data_a_bd
    data_random = data_ra_ac if idx < 3 else data_ra_bd
    ax.set_xlim([5e-7, 1.5e-2])
    ax.set_ylim([8e-5, 5.5e-3])
    plot_stress_combined(ax, data_act, data_random, data_pas, data_act_only, group)
    ax.text(-0.15, 1.035, rf"$\textbf{{{labels[idx]}}}$", transform=ax.transAxes, fontsize=fontsize, fontweight='bold')
    β_val = group[0]
    ax.text(0.65, 0.05, rf"$\phi={phis[idx]}$", transform=ax.transAxes, fontsize=fontsize-2)
    ax.text(0.65, 0.15, rf"$\beta={β_val:.2f}$", transform=ax.transAxes, fontsize=fontsize-2)
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=range(1,10), numticks=12))
    ax.tick_params(axis='x', which='minor', direction='in', length=2)
    if idx in [1, 4]:
        ax.set_ylim([1e-4, 5.5e-3])
    #    ax.axvline(1e-6, linestyle=':', linewidth=1)
    #    ax.axvline(1e-2, linestyle=':', linewidth=1)

# ---------------------------
# Save & show
# ---------------------------
fig.savefig('SI_fig6.pdf', dpi=300)
fig.savefig('SI_fig6.png', dpi=300)
plt.show()