#!/usr/bin/env python3
import os
import glob
import re
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from matplotlib.ticker import AutoMinorLocator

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
# β-values and φ’s for combined panels
# ---------------------------
beta_values = [0.5, 0.54, 0.96, 1.04, 1.86, 2.0]
phi_ac = 0.68   # panels (a) & (d)
phi_bd = 0.69   # panels (b) & (e)

# ---------------------------
# Herschel–Bulkley model
# ---------------------------
def herschel_bulkley_model(sr, sigma_Y, k, n):
    """
    Herschel–Bulkley constitutive relation:
        σ = σ_Y + k·(γ̇)^n
    """
    return sigma_Y + k * sr**n

def load_pdf_csv(fn):
    """
    Load two-column CSV with header names 'sigma_xy' and 'pdf'
    using numpy.genfromtxt (no pandas needed).
    """
    data = np.genfromtxt(fn, delimiter=',', names=True, dtype=float)
    return data['sigma_xy'], data['pdf']

# ---------------------------
# Load & filter CSVs by β and φ (without pandas)
# ---------------------------
def load_filtered(data_dir, beta_list, phi_value, atol=1e-6):
    """
    Scan `data_dir` for CSVs named pattern *_beta_<β>_phi_<φ>.csv,
    load them via numpy.genfromtxt, and return dict mapping β → structured array 
    for files matching phi_value.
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

                # We allow either
                #   • “active”‐style columns:  'shear_rate' + 'sigma_xy_mean'
                #   • OR “passive”‐style columns: 'gamma_dot' + 'shear_stress'
                has_active_fields = ('shear_rate'    in data.dtype.names and
                                     'sigma_xy_mean' in data.dtype.names)
                has_passive_fields = ('gamma_dot'     in data.dtype.names and
                                     'shear_stress'   in data.dtype.names)

                if not (has_active_fields or has_passive_fields):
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
        print(f"[Warning] No data files found for β = {missing} at φ = {phi_value} in '{data_dir}'")
    return out

# ---------------------------
# Paths for active & passive data
# ---------------------------
shear_stress_active_dir  = "shear_stress/active_passive/data"
shear_stress_passive_dir = "shear_stress/passive/data"

shear_stress_pdfs_active_dir  = "shear_stress_pdfs/active_passive/data"
shear_stress_pdfs_passive_dir = "shear_stress_pdfs/passive/data"

# Load active + passive for φ = 0.68 & 0.69
data_ac  = load_filtered(shear_stress_active_dir,  beta_values, phi_ac)
data_bd  = load_filtered(shear_stress_active_dir,  beta_values, phi_bd)
data_pc  = load_filtered(shear_stress_passive_dir, beta_values, phi_ac)
data_pd  = load_filtered(shear_stress_passive_dir, beta_values, phi_bd)

# ---------------------------
# Marker & color settings
# ---------------------------
marker_styles = ['D', '^', 'h', 'H', '>', 's']
# Active: filled colors
'''
active_colors = [
    '#1b9e77',  # dark teal
    '#d95f02',  # dark orange
    '#7570b3',  # dark purple
    '#e7298a',  # dark magenta
    '#66a61e',  # dark green
    '#e6ab02',  # dark yellow
]
'''

active_colors = [
    '#264653',  # deep teal
    '#2a9d8f',  # dark blue
    '#e9c46a',  # muted mustard
    '#f4a261',  # warm amber
    '#e76f51',  # brick red
    '#6a4c93',  # rich purple
]

# Passive: same colors but hollow markers (facecolor='none')
passive_edge_colors = active_colors

# ---------------------------
# Additional φ-values for panels c & f
# ---------------------------
phi_hc = 0.67   # new
phi_ec = 0.70
phi_fc = 0.71
phi_gc = 0.72

# Styling per φ for scatter (panels c & f)
'''
style = {
    phi_hc: {'marker': '*', 'color': 'C5'},
    phi_ac: {'marker': 'o', 'color': 'C0'},
    phi_bd: {'marker': 's', 'color': 'C1'},
    phi_ec: {'marker': 'D', 'color': 'C2'},
    phi_fc: {'marker': '^', 'color': 'C3'},
    phi_gc: {'marker': 'h', 'color': 'C4'},
}
'''

style = {
    phi_hc: {'marker': '*', 'color': '#264653'},  # deep teal
    phi_ac: {'marker': 'o', 'color': '#2a9d8f'},  # dark blue
    phi_bd: {'marker': 's', 'color': '#e9c46a'},  # muted mustard
    phi_ec: {'marker': 'D', 'color': '#f4a261'},  # warm amber
    phi_fc: {'marker': '^', 'color': '#e76f51'},  # brick red
    phi_gc: {'marker': 'h', 'color': '#6a4c93'},  # rich purple
}


# ---------------------------
# Discover all φ and β values from active data filenames
# ---------------------------
all_active_files = glob.glob(os.path.join(shear_stress_active_dir, "shear_stress_phi_*.csv"))
phi_list_act = sorted({
    float(re.search(r"phi_([0-9]+(?:\.[0-9]+)?)_", f).group(1))
    for f in all_active_files
})
beta_list = sorted({
    float(re.search(r"beta_([0-9]+(?:\.[0-9]+)?)\.csv$", f).group(1))
    for f in all_active_files
})

# ---------------------------
# Discover all φ values from passive data filenames
# ---------------------------
all_passive_files = glob.glob(os.path.join(shear_stress_passive_dir, "shear_stress_phi_*.csv"))
phi_list_pas = sorted({
    float(re.search(r"phi_([0-9]+(?:\.[0-9]+)?)_", f).group(1))
    for f in all_passive_files
})

# ---------------------------
# Union of φ lists
# ---------------------------
phi_list = sorted(set(phi_list_act) | set(phi_list_pas))

# ---------------------------
# Load all ACTIVE data into nested dict: data_all_act[φ][β] -> structured array
# ---------------------------
data_all_act = {}
for fpath in all_active_files:
    mφ = re.search(r"phi_([0-9]+(?:\.[0-9]+)?)_", fpath)
    mβ = re.search(r"beta_([0-9]+(?:\.[0-9]+)?)\.csv$", fpath)
    if not (mφ and mβ):
        continue
    φ = float(mφ.group(1))
    β = float(mβ.group(1))
    arr = np.genfromtxt(fpath, delimiter=',', names=True)
    data_all_act.setdefault(φ, {})[β] = arr

# ---------------------------
# Load all PASSIVE data into nested dict: data_all_pas[φ][β]
# ---------------------------
data_all_pas = {}
for fpath in all_passive_files:
    mφ = re.search(r"phi_([0-9]+(?:\.[0-9]+)?)_", fpath)
    mβ = re.search(r"beta_([0-9]+(?:\.[0-9]+)?)\.csv$", fpath)
    if not (mφ and mβ):
        continue
    φ = float(mφ.group(1))
    β = float(mβ.group(1))
    arr = np.genfromtxt(fpath, delimiter=',', names=True)
    data_all_pas.setdefault(φ, {})[β] = arr

# ---------------------------
# Helper to get σ at a fixed shear rate for ACTIVE
# ---------------------------
sr0 = 1e-6

def stress_at_sr_active(arr, sr):
    """
    Given a structured array with 'shear_rate' and 'sigma_xy_mean',
    find σ at the shear rate closest to sr.
    """
    shear_rates = arr['shear_rate']
    idx = np.abs(shear_rates - sr).argmin()
    return arr['sigma_xy_mean'][idx]

# ---------------------------
# Helper to get σ at a fixed shear rate for PASSIVE
# ---------------------------
def stress_at_sr_passive(arr, sr):
    """
    Given a structured array with 'gamma_dot' and 'shear_stress',
    find σ at the gamma_dot closest to sr.
    """
    gamma_vals = arr['gamma_dot']
    idx = np.abs(gamma_vals - sr).argmin()
    return arr['shear_stress'][idx]

# ---------------------------
# Compute stress & viscosity per φ for ACTIVE data (for panels c & f)
# ---------------------------
stress_per_phi_act = {}
visc_per_phi_act   = {}
for φ in phi_list:
    if φ not in data_all_act:
        continue
    βs = sorted(data_all_act[φ].keys())
    σs = [stress_at_sr_active(data_all_act[φ][β], sr0) for β in βs]
    stress_per_phi_act[φ] = (βs, σs)
    visc_per_phi_act[φ]   = (βs, [σ / sr0 for σ in σs])

# ---------------------------
# Compute stress & viscosity per φ for PASSIVE data (for panels c & f)
# ---------------------------
stress_per_phi_pas = {}
visc_per_phi_pas   = {}
for φ in phi_list:
    if φ not in data_all_pas:
        continue
    βs = sorted(data_all_pas[φ].keys())
    σs = [stress_at_sr_passive(data_all_pas[φ][β], sr0) for β in βs]
    stress_per_phi_pas[φ] = (βs, σs)
    visc_per_phi_pas[φ]   = (βs, [σ / sr0 for σ in σs])

# ---------------------------
# Axis styling helper
# ---------------------------
def style_axis(ax):
    ax.set_xscale('log')
    ax.tick_params(axis='both', labelsize=labelsize, direction='in',
                   which='both', top=False, right=False)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))

# ---------------------------
# Build figure & panels (2 rows × 3 columns)
# ---------------------------
fig = plt.figure(figsize=(12, 8))
ax1 = plt.subplot2grid((2, 3), (0, 0))  # (a)
ax2 = plt.subplot2grid((2, 3), (0, 1))  # (b)
ax3 = plt.subplot2grid((2, 3), (0, 2))  # (c)
ax4 = plt.subplot2grid((2, 3), (1, 0))  # (d)
ax5 = plt.subplot2grid((2, 3), (1, 1))  # (e)
ax6 = plt.subplot2grid((2, 3), (1, 2))  # (f)
fig.subplots_adjust(left=0.075, right=0.975,
                    bottom=0.08, top=0.95,
                    wspace=0.35, hspace=0.35)

# Axis limits for original stress/vis panels
x_limits        = [5.0e-7, 1.5e-2]
y_limits_stress = [4e-5, 5e-3]
y_limits_visc   = [2e-1, 2e3]

# ---------------------------
# Panel (a): stress φ = 0.68 (ACTIVE vs PASSIVE)
# ---------------------------
def plot_stress_combined(ax, data_act, data_pas, betas):
    ax.tick_params(labelsize=labelsize)
    from matplotlib.lines import Line2D

    # Legend proxies: only ACTIVE markers
    proxies = []
    labels  = []
    for i, β in enumerate(betas):
        proxies.append(
            Line2D([0], [0],
                   marker=marker_styles[i],
                   color='none',
                   markerfacecolor=active_colors[i],
                   markeredgecolor=active_colors[i],
                   markersize=np.sqrt(point_size),
                   linewidth=1.0)
        )
        labels.append(rf'${β:.2f}$')


        ax.legend(proxies, labels,
              loc='lower right',
              fontsize=fontsize-6,
              title=r'{\sffamily $\beta = R_p / R_a$}',
              title_fontsize=labelsize,
              frameon=False,
              ncol=2,
              columnspacing=0.3,
              labelspacing=0.3,
              handletextpad=0.0)


    for i, β in enumerate(betas):
        # Active data: “shear_rate” + “sigma_xy_mean”
        dataA = data_act.get(β)
        if dataA is not None and 'shear_rate' in dataA.dtype.names and 'sigma_xy_mean' in dataA.dtype.names:
            sr = dataA['shear_rate']
            st = dataA['sigma_xy_mean']
            mk, col = marker_styles[i], active_colors[i]
            ax.scatter(sr, st,
                       marker=mk, edgecolor=col, facecolor=col,
                       s=point_size, linewidths=1.0, alpha=0.9)
            # Fit & plot ACTIVE curve
            try:
                popt, pcov = curve_fit(
                    herschel_bulkley_model, sr, st,
                    p0=[0.1, 1.0, 0.5],
                    bounds=([0, 0, 0], [np.inf, np.inf, 1])
                )
                sigma_Y, k, n = popt
                sigma_Y_err = np.sqrt(np.diag(pcov))[0]
                if sigma_Y > 0 and sigma_Y_err < 0.2 * sigma_Y:
                    fit_sr = np.logspace(np.log10(np.min(sr)),
                                         np.log10(np.max(sr)), 100)
                    fit_st = herschel_bulkley_model(fit_sr, *popt)
                    ax.plot(fit_sr, fit_st, linestyle='-', color=col)
                else:
                    print(f"[Warning] Active fit β={β} rejected: σ_Y err={sigma_Y_err:.3e}, σ_Y={sigma_Y:.3e}")
            except RuntimeError:
                print(f"[Warning] Active fit failed for β={β}")

        # Passive data: “gamma_dot” + “shear_stress”
        dataP = data_pas.get(β)
        if dataP is not None and 'gamma_dot' in dataP.dtype.names and 'shear_stress' in dataP.dtype.names:
            sr = dataP['gamma_dot']
            st = dataP['shear_stress']
            mk, ec = marker_styles[i], passive_edge_colors[i]
            ax.scatter(sr, st,
                       marker=mk, edgecolor=ec, facecolor='none',
                       s=point_size, linewidths=1.0, alpha=0.9)
            # Fit & plot PASSIVE curve
            try:
                popt, pcov = curve_fit(
                    herschel_bulkley_model, sr, st,
                    p0=[0.1, 1.0, 0.5],
                    bounds=([0, 0, 0], [np.inf, np.inf, 1])
                )
                sigma_Y, k, n = popt
                sigma_Y_err = np.sqrt(np.diag(pcov))[0]
                if sigma_Y > 0 and sigma_Y_err < 0.2 * sigma_Y:
                    fit_sr = np.logspace(np.log10(np.min(sr)),
                                         np.log10(np.max(sr)), 100)
                    fit_st = herschel_bulkley_model(fit_sr, *popt)
                    ax.plot(fit_sr, fit_st, linestyle='--', color=ec)
                else:
                    print(f"[Warning] Passive fit β={β} rejected: σ_Y err={sigma_Y_err:.3e}, σ_Y={sigma_Y:.3e}")
            except RuntimeError:
                print(f"[Warning] Passive fit failed for β={β}")

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r"$\dot\gamma$", fontsize=fontsize+2)
    ax.set_ylabel(r"$\langle\sigma_{xy}\rangle$", fontsize=fontsize+2)
    ax.grid(False)

# Panel (a)
plot_stress_combined(ax1, data_ac, data_pc, beta_values)
ax1.set_xlim(x_limits)
ax1.set_ylim(y_limits_stress)
ax1.text(-0.15, 1.035, r"$\textbf{a}$", transform=ax1.transAxes,
         fontsize=fontsize, fontweight='bold')
ax1.text(0.05, 0.90, r"$\phi=0.68$", transform=ax1.transAxes,
         fontsize=fontsize-2)




# ---------------------------
# Panel (b): stress φ = 0.69
# ---------------------------
plot_stress_combined(ax2, data_bd, data_pd, beta_values)
ax2.set_xlim(x_limits)
ax2.set_ylim(y_limits_stress)
ax2.text(-0.15, 1.035, r"$\textbf{b}$", transform=ax2.transAxes,
         fontsize=fontsize, fontweight='bold')
ax2.text(0.05, 0.90, r"$\phi=0.69$", transform=ax2.transAxes,
         fontsize=fontsize-2)


# remove legend in panel b
leg = ax2.get_legend()
if leg:
    leg.remove()


# ---------------------------
# Panel (c): σ vs β scatter for the six styled φ’s (with passive open markers)
# ---------------------------
style_axis(ax3)
for φ in (phi_hc, phi_ac, phi_bd, phi_ec, phi_fc, phi_gc):
    # Active points (filled)
    if φ in stress_per_phi_act:
        βs_act, σs_act = stress_per_phi_act[φ]
        sty = style[φ]
        ax3.plot(βs_act, σs_act, **sty)
        ax3.scatter(
            βs_act, σs_act,
            marker=sty['marker'],
            edgecolors='black', facecolors=sty['color'],
            s=point_size, linewidths=1.2, alpha=0.9,
            label=r"${:.2f}$".format(φ)
        )
    # Passive points (open, border color = same φ‐color)
    if φ in stress_per_phi_pas:
        βs_pas, σs_pas = stress_per_phi_pas[φ]
        sty = style[φ]
        ax3.plot(βs_pas, σs_pas, '--', color=sty['color'])
        ax3.scatter(
            βs_pas, σs_pas,
            marker=sty['marker'],
            edgecolors=sty['color'], facecolors='none',
            s=point_size, linewidths=1.0, alpha=0.9
        )

ax3.set_ylabel(
    r'$\langle\sigma_{xy}\rangle\,(\dot{\gamma}=10^{-6})$',
    fontsize=fontsize + 2
)
ax3.set_yscale('log')
ax3.set_xlabel(r'$\beta = R_p / R_a$', fontsize=fontsize + 2)
ax3.text(-0.15, 1.035, r"$\textbf{c}$", transform=ax3.transAxes,
         fontsize=fontsize, fontweight='bold')
#ax3.set_ylim(y_limits_stress)
ax3.set_ylim(3e-5, 3e-3)

ax3.legend(
    title=r"$\phi$",
    fontsize=labelsize,
    title_fontsize=labelsize,
    loc='lower right',
    bbox_to_anchor=(0.85, 0.05),
    bbox_transform=ax3.transAxes,
    borderaxespad=0.0,
    borderpad=0.0,
    frameon=False,
    ncol=3,
    labelspacing=0.1,
    handletextpad=-0.2,
    columnspacing=0.2
)

# ---------------------------
# Reference line η ∝ γ̇⁻¹
# ---------------------------
x_ref = np.logspace(-3, -1, 100)
y_ref = 0.01 / x_ref



for i, β in enumerate(beta_values):
    # Find all CSVs for this φ and β
    # filenames like "phi_0.68_size_β_sr_<sr>.csv"
    pattern = os.path.join(shear_stress_pdfs_active_dir,
        f"phi_{phi_ac:.2f}_size_{β:.2f}_sr_1.0e-06.csv"
    )
    
    # glob returns matches like "phi_0_68_size_1_50_sr_1e-06.csv"
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"[Warning] No files found for β={β}")
        continue

    # For each shear rate run, plot its PDF
    for fn in files:
        # extract sr from filename
        m = re.search(r"_sr_([0-9]+e[+-]\d+)\.csv$", fn)
        sr = float(m.group(1).replace('_','.') if m else np.nan)
        
        x, pdf = load_pdf_csv(fn)
        ax4.loglog(
            x, pdf,
            label=rf"$\beta = R_p / R_a={β:.2f},\ \dot\gamma={sr:.1e}$",
            color=active_colors[i],
            marker=marker_styles[i],
            markevery=50,
            markersize=6,
            linewidth=1,
            alpha=0.8
        )
    pattern = os.path.join(shear_stress_pdfs_passive_dir,
        f"phi_{phi_ac:.2f}_size_{β:.2f}_sr_1.0e-06.csv"
    )
    
    # glob returns matches like "phi_0_68_size_1_50_sr_1e-06.csv"
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"[Warning] No files found for β={β}")
        continue

    # For each shear rate run, plot its PDF
    for fn in files:
        # extract sr from filename
        m = re.search(r"_sr_([0-9]+e[+-]\d+)\.csv$", fn)
        sr = float(m.group(1).replace('_','.') if m else np.nan)
        
        x, pdf = load_pdf_csv(fn)
        ax4.loglog(
            x, pdf,
            linestyle='--',                           # dashed line
            color=active_colors[i],                   # line color
            marker=marker_styles[i],                  # marker style
            markerfacecolor='none',                   # hollow marker
            markeredgecolor=active_colors[i],         # marker edge color
            markevery=50,
            markersize=6,
            linewidth=1,
            alpha=0.8,
            label=rf"$\beta = R_p / R_a={β:.2f},\ \dot\gamma={sr:.1e}$"
        )




ax4.set_xlim(0.00001, 0.003)
ax4.set_ylim(50, 10000)
ax4.tick_params(labelsize=labelsize)
ax4.set_xlabel(r"$\sigma_{xy}\,(\dot{\gamma}=10^{-6})$", fontsize=fontsize)
ax4.set_ylabel(r"$\mathrm{PDF}$",           fontsize=fontsize)
ax4.text(-0.15, 1.035, r"$\textbf{d}$", transform=ax4.transAxes,
         fontsize=fontsize, fontweight='bold')
ax4.text(0.65, 0.90, r"$\phi=0.68$", transform=ax4.transAxes,
         fontsize=fontsize-2)



for i, β in enumerate(beta_values):
    # Find all CSVs for this φ and β
    # filenames like "phi_0.68_size_β_sr_<sr>.csv"
    pattern = os.path.join(shear_stress_pdfs_active_dir,
        f"phi_{phi_bd:.2f}_size_{β:.2f}_sr_1.0e-06.csv"
    )
    
    # glob returns matches like "phi_0_68_size_1_50_sr_1e-06.csv"
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"[Warning] No files found for β={β}")
        continue

    # For each shear rate run, plot its PDF
    for fn in files:
        # extract sr from filename
        m = re.search(r"_sr_([0-9]+e[+-]\d+)\.csv$", fn)
        sr = float(m.group(1).replace('_','.') if m else np.nan)
        
        x, pdf = load_pdf_csv(fn)
        ax5.loglog(
            x, pdf,
            label=rf"$\beta = R_p / R_a={β:.2f},\ \dot\gamma={sr:.1e}$",
            color=active_colors[i],
            marker=marker_styles[i],
            markevery=50,
            markersize=6,
            linewidth=1,
            alpha=0.8
        )



    pattern = os.path.join(shear_stress_pdfs_passive_dir,
        f"phi_{phi_bd:.2f}_size_{β:.2f}_sr_1.0e-06.csv"
    )
    
    # glob returns matches like "phi_0_68_size_1_50_sr_1e-06.csv"
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"[Warning] No files found for β={β}")
        continue

    # For each shear rate run, plot its PDF
    for fn in files:
        # extract sr from filename
        m = re.search(r"_sr_([0-9]+e[+-]\d+)\.csv$", fn)
        sr = float(m.group(1).replace('_','.') if m else np.nan)
        
        x, pdf = load_pdf_csv(fn)
        ax5.loglog(
            x, pdf,
            linestyle='--',                           # dashed line
            color=active_colors[i],                   # line color
            marker=marker_styles[i],                  # marker style
            markerfacecolor='none',                   # hollow marker
            markeredgecolor=active_colors[i],         # marker edge color
            markevery=50,
            markersize=6,
            linewidth=1,
            alpha=0.8,
            label=rf"$\beta = R_p / R_a={β:.2f},\ \dot\gamma={sr:.1e}$"
        )

ax5.set_xlim(0.00001, 0.003)
ax5.set_ylim(50, 10000)
ax5.tick_params(labelsize=labelsize)
ax5.set_xlabel(r"$\sigma_{xy}\,(\dot{\gamma}=10^{-6})$", fontsize=fontsize)
ax5.set_ylabel(r"$\mathrm{PDF}$",           fontsize=fontsize)

ax5.text(-0.15, 1.035, r"$\textbf{e}$", transform=ax5.transAxes,
         fontsize=fontsize, fontweight='bold')
ax5.text(0.65, 0.90, r"$\phi=0.69$", transform=ax5.transAxes,
         fontsize=fontsize-2)


# ---------------------------
# Panel (f): viscosity η vs φ for β = 0.5 and 2.0
# ---------------------------
#ax6.clear()
#style_axis(ax6)

for i, β in enumerate(beta_values):
    phis_act, ηs_act = [], []
    phis_pas, ηs_pas = [], []
    for φ in phi_list:
        # ACTIVE
        if φ in data_all_act and β in data_all_act[φ]:
            σ = stress_at_sr_active(data_all_act[φ][β], sr0)
            phis_act.append(φ)
            ηs_act.append(σ / sr0)
        # PASSIVE
        if φ in data_all_pas and β in data_all_pas[φ]:
            σ = stress_at_sr_passive(data_all_pas[φ][β], sr0)
            phis_pas.append(φ)
            ηs_pas.append(σ / sr0)

    # plot ACTIVE (solid)
    ax6.plot(phis_act, ηs_act,
             #markersize= 7.5,
             marker=marker_styles[i],
             linestyle='-',
             color=active_colors[i]
            )
    # plot PASSIVE (dashed, hollow)
    ax6.plot(phis_pas, ηs_pas,
             marker=marker_styles[i],
             color=active_colors[i], 
             linestyle='--',
             #markersize= 7.5,
             markerfacecolor='none',
             markeredgecolor=active_colors[i]
             )

ax6.set_xlabel(r'$\phi$', fontsize=fontsize+2)
ax6.set_ylabel(r"$\eta (\dot{\gamma}=10^{-6})$", fontsize=fontsize + 2)
ax6.set_xscale('linear')
ax6.set_yscale('log')
ax6.set_xlim(0.649, 0.721)
ax6.set_ylim(60, 2.5e3)
ax6.text(-0.15, 1.035, r"$\textbf{f}$", transform=ax6.transAxes,
         fontsize=fontsize, fontweight='bold')
ax6.tick_params(axis='both', which='both', labelsize=labelsize)
ax6.xaxis.set_minor_locator(AutoMinorLocator(2))   # 4 minor intervals per major
ax6.tick_params(axis='x',
                which='minor',
                direction='in',
                length=4,
                labelsize=labelsize)


# ---------------------------
# Ticks for β on x-axis (a & c) and y-axis (b & d)
# ---------------------------
ax3.xaxis.set_minor_locator(AutoMinorLocator(5))
ax3.tick_params(axis='x', which='minor', direction='in', length=4, labelsize=labelsize)

beta_ticks = np.arange(0.5, 2.01, 0.1)
label_positions = [0.5, 1.0, 2.0]
beta_labels = [
    rf"${x:.1f}$" if any(np.isclose(x, pos, atol=1e-6) for pos in label_positions)
    else ""
    for x in beta_ticks
]


ax3.set_xscale('log')
ax3.set_xticks(beta_ticks)
ax3.set_xticklabels(beta_labels, fontsize=labelsize)
ax3.tick_params(axis='both', which='both', labelsize=labelsize)

'''
for ax in (ax2, ax4):
    ax.set_yscale('log')
    ax.set_yticks(beta_ticks)
    ax.set_yticklabels(beta_labels, fontsize=labelsize)
    ax.tick_params(axis='both', which='both', labelsize=labelsize)
'''

# ---------------------------
# Save & show
# ---------------------------
fig.savefig('fig1.pdf', dpi=600)
fig.savefig('fig1.png', dpi=600)
plt.show()
