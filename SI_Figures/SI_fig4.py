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
    [0.50],   # panels a, d
    [0.96],   # panels b, e
    [2.00],   # panels c, f
]
phi_ac = 0.68   # first row
phi_bd = 0.69   # second row

# ---------------------------
# Herschel–Bulkley model & fit helper
def herschel_bulkley(sr, sigma_Y, k, n):
    """
    Herschel–Bulkley constitutive relation:
        σ = σ_Y + k·(γ̇)^n
    """
    return sigma_Y + k * sr**n

# ---------------------------
# Load & filter CSVs by β and φ
def load_filtered(data_dir, beta_list, phi_value, atol=1e-6):
    out = {β: None for β in np.concatenate(beta_list)}
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Data directory '{data_dir}' does not exist.")
    for fn in os.listdir(data_dir):
        if not fn.endswith('.csv'):
            continue
        parts = fn[:-4].split('_')
        try:
            phi  = float(parts[parts.index('phi') + 1])
            beta = float(parts[parts.index('beta') + 1])
        except (ValueError, IndexError):
            continue
        if any(np.isclose(beta, β, atol=atol) for β in np.concatenate(beta_list)) and \
           np.isclose(phi, phi_value, atol=atol):
            data = np.genfromtxt(os.path.join(data_dir, fn), delimiter=',', names=True, dtype=float)
            out[beta] = data
    return out

# ---------------------------
# Paths & Load data
shear_stress_active_passive_dir  = "../Fixed_Pe/shear_stress/active_passive/data"
shear_stress_passive_dir         = "../Fixed_Pe/shear_stress/passive/data"
shear_stress_active_dir          = "../Fixed_Pe/shear_stress/active/data"

data_ap_ac  = load_filtered(shear_stress_active_passive_dir, beta_groups, phi_ac)
data_pp_ac  = load_filtered(shear_stress_passive_dir,       beta_groups, phi_ac)
data_aa_ac  = load_filtered(shear_stress_active_dir,        beta_groups, phi_ac)

data_ap_bd  = load_filtered(shear_stress_active_passive_dir, beta_groups, phi_bd)
data_pp_bd  = load_filtered(shear_stress_passive_dir,       beta_groups, phi_bd)
data_aa_bd  = load_filtered(shear_stress_active_dir,        beta_groups, phi_bd)

# ---------------------------
# Styling
interaction_colors = {
    'PP': 'lightblue',    # passive–passive
    'AP': 'crimson',     # active–passive
    'AA': 'darkgreen',   # active–active
}
interaction_markers = {
    'PP': 's',
    'AP': 'o',
    'AA': '^',
}
interaction_linestyles = {
    'PP': '-',
    'AP': '-',
    'AA': '-'
}

# ---------------------------
# Plotting combined stress & H-B fits
def plot_stress_combined(ax, data_ap, data_pp, data_aa, betas):
    ax.tick_params(labelsize=labelsize)

    # Interaction legend
    proxies, labels = [], []
    for key in ['PP', 'AP', 'AA']:
        proxies.append(Line2D([0],[0], marker=interaction_markers[key], linestyle=interaction_linestyles[key],
                              color=interaction_colors[key], markersize=np.sqrt(point_size)))
        labels.append({'PP':'passive','AP':'mixed','AA':'active'}[key])
    leg1 = ax.legend(proxies, labels, loc='lower right', fontsize=labelsize-2, frameon=False)
    ax.add_artist(leg1)

    # β-value legend
    b_proxies, b_labels = [], []
    #for β in betas:
        #b_proxies.append(Line2D([0],[0], marker='D', linestyle='', color='gray', markersize=np.sqrt(point_size)))
        #b_labels.append(rf"$\beta={β:.2f}$")
    ax.legend(b_proxies, b_labels, loc='upper left', fontsize=labelsize-4, frameon=False)

    # Data & fits
    for key, data_dict in [('AP', data_ap), ('AA', data_aa), ('PP', data_pp)]:
        color = interaction_colors[key]
        for β in betas:
            data = data_dict.get(β)
            if data is None: continue
            sr = data['shear_rate'] if key=='AP' else data['gamma_dot']
            st = data['sigma_xy_mean'] if key=='AP' else data['shear_stress']
            ax.scatter(sr, st, marker=interaction_markers[key], color=color, s=point_size, alpha=0.9)

            # HB fit
            try:
                popt, pcov = curve_fit(herschel_bulkley, sr, st,
                                       p0=[0.1,1,0.5],
                                       bounds=([0,0,0],[np.inf,np.inf,1]),
                                       maxfev=10000)
                sigma_Y_err = np.sqrt(np.diag(pcov))[0]
                if popt[0] > 0 and sigma_Y_err < 0.2 * popt[0]:
                    fit_sr = np.logspace(np.log10(sr.min()), np.log10(sr.max()), 100)
                    ax.plot(fit_sr, herschel_bulkley(fit_sr, *popt), ls='-', color=color)
            except Exception:
                pass

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r"$\dot\gamma$", fontsize=fontsize+2)
    ax.set_ylabel(r"$\langle\sigma_{xy}\rangle$", fontsize=fontsize+2)

# Build figure & panels (2×3)
fig, axes = plt.subplots(2,3, figsize=(12,8))
fig.subplots_adjust(left=0.075, right=0.975, bottom=0.08, top=0.95, wspace=0.35, hspace=0.35)
ax_list = axes.flatten()
labels = ['a','b','c','d','e','f']
phis = [phi_ac]*3 + [phi_bd]*3

for idx, ax in enumerate(ax_list):
    group = beta_groups[idx%3]
    ap, pp, aa = (data_ap_ac, data_pp_ac, data_aa_ac) if idx<3 else (data_ap_bd, data_pp_bd, data_aa_bd)
    ax.set_xlim([5e-7,1.5e-2])
    ax.set_ylim([2e-6,5.5e-3])
    plot_stress_combined(ax, ap, pp, aa, group)
    ax.text(-0.15,1.035, rf"$\textbf{{{labels[idx]}}}$", transform=ax.transAxes,
            fontsize=fontsize, fontweight='bold')
    ax.text(0.05,0.90, rf"$\phi={phis[idx]:.2f},\;\beta={group[0]:.2f}$",
            transform=ax.transAxes, fontsize=fontsize-2)
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=range(1,10), numticks=12))
    ax.tick_params(axis='x', which='minor', direction='in', length=2)

# Save & show
fig.savefig('SI_fig4.pdf', dpi=300)
fig.savefig('SI_fig4.png', dpi=300)
plt.show()
