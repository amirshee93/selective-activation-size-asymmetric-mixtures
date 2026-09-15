#!/usr/bin/env python3
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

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
# β-values and φ’s
# ---------------------------
beta_values = [0.5, 0.54, 0.96, 1.04, 1.86, 2.0]
phi_ac = 0.68   # panels (a) & (c)
phi_bd = 0.69   # panels (b) & (d)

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
# Load & filter CSVs by β and φ (without pandas)
# ---------------------------
def load_filtered(data_dir, beta_list, phi_value, atol=1e-6):
    """
    Scan `data_dir` for CSVs named with pattern *_beta_<β>_phi_<φ>.csv,
    load them via numpy.genfromtxt, and return a dict mapping each β
    in beta_list to its structured array where φ matches phi_value.
    """
    out = {β: None for β in beta_list}
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Data directory '{data_dir}' does not exist.")

    for fn in os.listdir(data_dir):
        if not fn.endswith('.csv'):
            continue
        parts = fn[:-4].split('_')
        try:
            phi_idx  = parts.index('phi')
            beta_idx = parts.index('beta')
            phi  = float(parts[phi_idx + 1])
            beta = float(parts[beta_idx + 1])
        except (ValueError, IndexError):
            continue

        if any(np.isclose(beta, β, atol=atol) for β in beta_list) and np.isclose(phi, phi_value, atol=atol):
            full_path = os.path.join(data_dir, fn)
            try:
                data = np.genfromtxt(full_path, delimiter=',', names=True, dtype=float)
                if 'shear_rate' not in data.dtype.names or 'sigma_xy_mean' not in data.dtype.names:
                    raise KeyError(f"Missing required columns in {fn}")
                for β in beta_list:
                    if np.isclose(beta, β, atol=atol):
                        out[β] = data
                        break
            except Exception as e:
                print(f"[Warning] Failed to load '{fn}': {e}")
                continue

    missing = [β for β, arr in out.items() if arr is None]
    if missing:
        print(f"[Warning] No data files found for β = {missing} at φ = {phi_value}")
    return out

data_dir = "data"
data_ac  = load_filtered(data_dir, beta_values, phi_ac)
data_bd  = load_filtered(data_dir, beta_values, phi_bd)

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
# Plot routines
# ---------------------------
def plot_stress(ax, data_dict, betas):
    ax.tick_params(labelsize=labelsize)
    # Create proxy artists for legend
    from matplotlib.lines import Line2D
    proxies = []
    labels  = []
    for i, β in enumerate(betas):
        proxies.append(Line2D([0], [0],
                              marker=marker_styles[i],
                              color='none',
                              markerfacecolor=colors[i],
                              markeredgecolor=colors[i],
                              markersize=np.sqrt(point_size),
                              linewidth=1.0))
        labels.append(rf'${β:.2f}$')
    ax.legend(proxies, labels,
              loc='lower right',
              fontsize=fontsize-6,
              title=r'$\beta$',
              title_fontsize=labelsize,
              frameon=False,
              ncol=2,
              columnspacing=0.2,
              labelspacing=0.25,
              handletextpad=-0.2)

    for i, β in enumerate(betas):
        data = data_dict.get(β)
        if data is None:
            continue
        sr = data['shear_rate']
        st = data['sigma_xy_mean']
        mk, col = marker_styles[i], colors[i]

        ax.scatter(sr, st,
                   marker=mk, edgecolor=col, facecolor=col,
                   s=point_size, linewidths=1.0, alpha=0.9)

        # Always attempt fit
        try:
            popt, pcov = curve_fit(
                herschel_bulkley_model, sr, st,
                p0=[0.1, 1.0, 0.5],
                bounds=([0, 0, 0], [np.inf, np.inf, 1])
            )
            sigma_Y, k, n = popt
            sigma_Y_err = np.sqrt(np.diag(pcov))[0]
            # Only plot if yield error < 20% of sigma_Y
            if sigma_Y > 0 and sigma_Y_err < 0.2 * sigma_Y:
                fit_sr = np.logspace(np.log10(np.min(sr)),
                                     np.log10(np.max(sr)), 100)
                fit_st = herschel_bulkley_model(fit_sr, *popt)
                ax.plot(fit_sr, fit_st, linestyle='-', color=col)
            else:
                print(f"[Warning] Fit for β={β} rejected: σ_Y err = {sigma_Y_err:.3e}, σ_Y = {sigma_Y:.3e}")
        except RuntimeError:
            print(f"[Warning] Fit failed for β = {β}")

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r"$\dot\gamma$", fontsize=fontsize+2)
    ax.set_ylabel(r"$\langle\sigma_{xy}\rangle$", fontsize=fontsize+2)
    ax.grid(False)


def plot_viscosity(ax, data_dict, betas):
    ax.tick_params(labelsize=labelsize)
    # Create proxy artists for legend
    from matplotlib.lines import Line2D
    proxies = []
    labels  = []
    for i, β in enumerate(betas):
        proxies.append(Line2D([0], [0],
                              marker=marker_styles[i],
                              color='none',
                              markerfacecolor=colors[i],
                              markeredgecolor=colors[i],
                              markersize=np.sqrt(point_size),
                              linewidth=1.0))
        labels.append(rf'${β:.2f}$')
    ax.legend(proxies, labels,
              loc='upper right',
              fontsize=fontsize-6,
              title=r'$\beta$',
              title_fontsize=labelsize,
              frameon=False,
              ncol=2,
              columnspacing=0.2,
              labelspacing=0.25,
              handletextpad=-0.2)

    for i, β in enumerate(betas):
        data = data_dict.get(β)
        if data is None:
            continue
        sr = data['shear_rate']
        st = data['sigma_xy_mean']
        # Avoid division by zero
        mask = sr > 0
        sr_nonzero = sr[mask]
        visc = st[mask] / sr_nonzero
        mk, col = marker_styles[i], colors[i]

        ax.scatter(sr_nonzero, visc,
                   marker=mk, edgecolor=col, facecolor=col,
                   s=point_size, linewidths=1.0, alpha=0.9)

        # Always attempt fit on (sr_nonzero, st[mask])
        try:
            popt, pcov = curve_fit(
                herschel_bulkley_model, sr_nonzero, st[mask],
                p0=[0.1, 1.0, 0.5],
                bounds=([0, 0, 0], [np.inf, np.inf, 1])
            )
            sigma_Y, k, n = popt
            sigma_Y_err = np.sqrt(np.diag(pcov))[0]
            # Only plot if yield error < 20% of sigma_Y
            if sigma_Y > 0 and sigma_Y_err < 0.2 * sigma_Y:
                fit_sr = np.logspace(np.log10(np.min(sr_nonzero)),
                                     np.log10(np.max(sr_nonzero)), 100)
                fit_st = herschel_bulkley_model(fit_sr, *popt)
                visc_fit = fit_st / fit_sr
                ax.plot(fit_sr, visc_fit, linestyle='-', color=col)
            else:
                print(f"[Warning] Viscosity‐fit for β={β} rejected: σ_Y err = {sigma_Y_err:.3e}, σ_Y = {sigma_Y:.3e}")
        except RuntimeError:
            print(f"[Warning] Viscosity fit failed for β = {β}")

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r"$\dot\gamma$", fontsize=fontsize+2)
    ax.set_ylabel(r"$\eta$", fontsize=fontsize+2)
    ax.grid(False)

# ---------------------------
# Build figure & panels
# ---------------------------
fig = plt.figure(figsize=(8,6))
ax1 = plt.subplot2grid((2,2),(0,0))
ax2 = plt.subplot2grid((2,2),(0,1))
ax3 = plt.subplot2grid((2,2),(1,0))
ax4 = plt.subplot2grid((2,2),(1,1))
fig.subplots_adjust(left=0.105, right=0.985,
                    bottom=0.10, top=0.94,
                    wspace=0.40, hspace=0.40)

# define axis limits
x_limits         = [5.0e-7, 1.5e-2]
y_limits_stress  = [4e-5, 5e-3]
y_limits_visc    = [2e-1, 2e3]

# Panel (a): stress φ = 0.68
plot_stress(ax1, data_ac, beta_values)
ax1.set_xlim(x_limits)
ax1.set_ylim(y_limits_stress)
ax1.text(-0.15, 1.025, r"$\textbf{a}$", transform=ax1.transAxes,
         fontsize=fontsize, fontweight='bold')
ax1.text(0.05, 0.90, r"$\phi=0.68$", transform=ax1.transAxes,
         fontsize=fontsize-2)

# Panel (b): stress φ = 0.69
plot_stress(ax2, data_bd, beta_values)
ax2.set_xlim(x_limits)
ax2.set_ylim(y_limits_stress)
ax2.text(-0.15, 1.025, r"$\textbf{b}$", transform=ax2.transAxes,
         fontsize=fontsize, fontweight='bold')
ax2.text(0.05, 0.90, r"$\phi=0.69$", transform=ax2.transAxes,
         fontsize=fontsize-2)

# reference line η ∝ γ̇⁻¹
x = np.logspace(-3, -1, 100)
y = 0.01 / x

# Panel (c): viscosity φ = 0.68
ax3.plot(x, y, linestyle='--', linewidth=2)
plot_viscosity(ax3, data_ac, beta_values)
ax3.set_xlim(x_limits)
ax3.set_ylim(y_limits_visc)
ax3.text(-0.15, 1.025, r"$\textbf{e}$", transform=ax3.transAxes,
         fontsize=fontsize, fontweight='bold')
ax3.text(0.05, 0.05, r"$\phi=0.68$", transform=ax3.transAxes,
         fontsize=fontsize-2)

# Panel (d): viscosity φ = 0.69
ax4.plot(x, y, linestyle='--', linewidth=2)
plot_viscosity(ax4, data_bd, beta_values)
ax4.set_xlim(x_limits)
ax4.set_ylim(y_limits_visc)
ax4.text(-0.15, 1.025, r"$\textbf{f}$", transform=ax4.transAxes,
         fontsize=fontsize, fontweight='bold')
ax4.text(0.05, 0.05, r"$\phi=0.69$", transform=ax4.transAxes,
         fontsize=fontsize-2)

plt.show()

# save to files
fig.savefig('shear_stress_phi_beta.pdf', dpi=600)
fig.savefig('shear_stress_phi_beta.png', dpi=600)
