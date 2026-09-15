#!/usr/bin/env python3
import os
import glob
import re
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import  FixedLocator, AutoMinorLocator, LogLocator, NullFormatter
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

beta_values = [0.5, 2.0, 0.54, 1.86, 0.96, 1.04]


# ---------------------------
# Volume fractions for scatter panels
# ---------------------------
phi_ac = 0.68
phi_bd = 0.69
phi_ec = 0.70
phi_fc = 0.71

# ---------------------------
# Styling per φ for scatter
# ---------------------------
style = {
    phi_ac: {'marker': 'o', 'color': 'C6'},
    phi_bd: {'marker': 's', 'color': 'C7'},
    phi_ec: {'marker': 'D', 'color': 'C8'},
    phi_fc: {'marker': '^', 'color': 'C9'},
}

# ---------------------------
# Herschel–Bulkley model & helpers
# ---------------------------
def herschel_bulkley_model(sr, sigma_Y, k, n):
    return sigma_Y + k * sr**n

def compute_yield_stress(sr, st, max_rel_error=0.25):
    """Fit Herschel–Bulkley and return σ_Y only if the relative 1σ error is below max_rel_error."""
    sr = np.asarray(sr, float)
    st = np.asarray(st, float)
    mask = np.isfinite(sr) & np.isfinite(st) & (sr > 0)
    sr, st = sr[mask], st[mask]
    if sr.size < 4:
        return np.nan
    try:
        popt, pcov = curve_fit(
            herschel_bulkley_model,
            sr, st,
            p0=[1e-4, 1.0, 0.5],
            bounds=([0, 0, 0], [np.inf, np.inf, 1]),
            maxfev=20000,
        )
    except Exception:
        return np.nan
    sigma_Y = float(popt[0])
    sigma_Y_err = float(np.sqrt(np.diag(pcov))[0])
    if sigma_Y > 0 and np.isfinite(sigma_Y_err) and (sigma_Y_err / sigma_Y) < max_rel_error:
        return sigma_Y
    return np.nan

# ---------------------------
# CSV loader (no pandas)
# ---------------------------
def load_csv_arrays(fn):
    """Read flow-curve CSV (shear_rate/sigma_xy_mean or gamma_dot/shear_stress)."""
    with open(fn, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        i_sr = header.index('shear_rate') if 'shear_rate' in header else header.index('gamma_dot')
        i_sy = header.index('sigma_xy_mean') if 'sigma_xy_mean' in header else header.index('shear_stress')
        sr_list, sy_list = [], []
        for row in reader:
            if not row or row[0].startswith('#'):
                continue
            sr_list.append(float(row[i_sr]))
            sy_list.append(float(row[i_sy]))
    return np.array(sr_list), np.array(sy_list)

# ---------------------------
# Data directory & discovery
# ---------------------------
data_dir = '../Fixed_Pe/yield_stress/active_passive/data'
all_files = glob.glob(os.path.join(data_dir, "shear_stress_phi_*.csv"))

phi_list = sorted({
    float(re.search(r"phi_([0-9]+(?:\.[0-9]+)?)_", f).group(1))
    for f in all_files
})
beta_list = sorted({
    float(re.search(r"beta_([0-9]+(?:\.[0-9]+)?)\.csv$", f).group(1))
    for f in all_files
})

# ---------------------------
# Load all data into nested dict: data[φ][β] -> (sr_array, st_array)
# ---------------------------
data = {φ: {} for φ in phi_list}
for f in all_files:
    mφ = re.search(r"phi_([0-9]+(?:\.[0-9]+)?)_", f)
    mβ = re.search(r"beta_([0-9]+(?:\.[0-9]+)?)\.csv$", f)
    if mφ and mβ:
        φ = float(mφ.group(1))
        β = float(mβ.group(1))
        data[φ][β] = load_csv_arrays(f)

# ---------------------------
# Build yield‐stress matrix (rows=β, cols=φ)
# ---------------------------
yield_matrix = np.full((len(beta_list), len(phi_list)), np.nan)
for i, β in enumerate(beta_list):
    for j, φ in enumerate(phi_list):
        if β in data[φ]:
            sr, st = data[φ][β]
            yield_matrix[i, j] = compute_yield_stress(sr, st)

# ---------------------------
# Also build per‐φ lists for scatter panels
# ---------------------------
def list_for_phi(phi_val):
    betas = sorted(data[phi_val].keys())
    ys = [compute_yield_stress(*data[phi_val][b]) for b in betas]
    return betas, ys

beta_ac, yield_ac = list_for_phi(phi_ac)
beta_bd, yield_bd = list_for_phi(phi_bd)
beta_ec, yield_ec = list_for_phi(phi_ec)
beta_fc, yield_fc = list_for_phi(phi_fc)

# ---------------------------
# shear‐rate of interest (for viscosity‐like panels)
# ---------------------------
sr0 = 1e-6
yield_visc_matrix = yield_matrix / sr0
yield_visc_ac = [y/sr0 for y in yield_ac]
yield_visc_bd = [y/sr0 for y in yield_bd]
yield_visc_ec = [y/sr0 for y in yield_ec]
yield_visc_fc = [y/sr0 for y in yield_fc]

# ---------------------------
# Compute bin edges for φ (linear) and β (log)
# ---------------------------
φ_edges = np.concatenate([
    [phi_list[0] - 0.5*(phi_list[1]-phi_list[0])],
    0.5*(np.array(phi_list[:-1]) + np.array(phi_list[1:])),
    [phi_list[-1] + 0.5*(phi_list[-1]-phi_list[-2])]
])
β_edges = np.concatenate([
    [beta_list[0] * 0.9],
    0.5*(np.array(beta_list[:-1]) + np.array(beta_list[1:])),
    [beta_list[-1] * 1.1]
])

# ---------------------------
# Helper to style scatter axes
# ---------------------------
def style_axis(ax):
    ax.set_xscale('log')
    ax.tick_params(axis='both',labelsize=labelsize, direction='in',
                   which='both', top=False, right=False)
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))



# ---------------------------
# Build figure & panels (2 rows × 3 columns)
# ---------------------------

fig = plt.figure(figsize=(12,7))
ax1 = plt.subplot2grid((2, 3), (0, 0))  # (a)
ax2 = plt.subplot2grid((2, 3), (0, 1))  # (b)
ax3 = plt.subplot2grid((2, 3), (0, 2))  # (c)
ax4 = plt.subplot2grid((2, 3), (1, 0), colspan=2)  # (d)
ax5 = plt.subplot2grid((2, 3), (1, 2))  # (e)
fig.subplots_adjust(left=0.075, right=0.975,
                    bottom=0.09, top=0.94,
                    wspace=0.35, hspace=0.45)
# ---------------------------
# Panel (a): σ_Y vs β scatter for all φ
# ---------------------------
style_axis(ax1)
for φ, βs, σYs in [
    (phi_ac, beta_ac, yield_ac),
    (phi_bd, beta_bd, yield_bd),
    (phi_ec, beta_ec, yield_ec),
    (phi_fc, beta_fc, yield_fc),
]:
    sty = style[φ]

    ax1.scatter(βs, σYs,
                marker=sty['marker'],
                edgecolors=sty['color'], facecolors=sty['color'],
                s=point_size, linewidths=1.0, alpha=0.9,
                label=r"${:.2f}$".format(φ))

    ax1.plot(
        βs, σYs,
        linestyle='-',
        color=sty['color'],
        linewidth=1.0,
        alpha=0.9,
    )




    # —— draw drop‐lines ——
    mask_valid = ~np.isnan(σYs)
    βs_valid = np.array(βs)[mask_valid]
    σs_valid = np.array(σYs)[mask_valid]
    #y_min = ax1.get_ylim()[0]
    y_min = 1e-5
    if βs_valid.size:
        if βs_valid[0] > beta_list[0]:
            ax1.vlines(βs_valid[0], y_min, σs_valid[0],
                       linestyles='--', colors=sty['color'],
                       linewidth=1.0, alpha=0.8)
        if βs_valid[-1] < beta_list[-1]:
            ax1.vlines(βs_valid[-1], y_min, σs_valid[-1],
                       linestyles='--', colors=sty['color'],
                       linewidth=1.0, alpha=0.8)



# Major ticks at 0.5, 1.0, 2.0
major_ticks = [0.5, 1.0, 2.0]
ax1.set_xticks(major_ticks)
ax1.set_xticklabels(['$0.5$', '$1.0$', '$2.0$'])

# Minor ticks at intervals of 0.1
minor_ticks = [round(x, 1) for x in np.arange(0.5, 2.01, 0.1) if round(x, 1) not in major_ticks]
ax1.set_xticks(minor_ticks, minor=True)
ax1.xaxis.set_minor_formatter(NullFormatter())

ax1.set_ylabel(r'$\sigma_{_Y}$', fontsize=fontsize+2)
ax1.set_yscale('log')
ax1.set_xlabel(r'$\beta = R_p / R_a$', fontsize=fontsize+2, labelpad=-2)
ax1.text(-0.15, 1.05, r"$\textbf{a}$", transform=ax1.transAxes,
         fontsize=fontsize, fontweight='bold')
ax1.set_ylim(1e-5, 2.2e-3)
ax1.set_xlim(0.48, 2.075)
ax1.legend(
    title=r"$\phi$",
    fontsize=labelsize,
    title_fontsize=labelsize,
    loc='lower center',
    bbox_to_anchor=(0.4, 0.025),
    bbox_transform=ax1.transAxes,
    frameon=False,
    ncol=1,
    labelspacing=0.1,
    handletextpad=-0.1,
    columnspacing=0.2
)



# ---------------------------
# Panel (b): σ_Y vs φ for selected β
# ---------------------------
# ---------------------------
# Marker & color settings
# ---------------------------
marker_styles = ['D', 'D', '^', '^', 'o', 'o']
# Active: filled colors

active_colors = [
    "#1b9e77",  # a rich teal
    "#1b9e77",  # a rich teal
    "#d95f02",  # a warm orange
    "#d95f02",  # a warm orange
    "#7570b3",  # a medium purple
    "#7570b3",  # a medium purple
]


for i, β in enumerate(beta_values):
    # compute σ_Y(φ) for this β over all φ
    sigY_vs_phi = [
        compute_yield_stress(*data[φ][β]) if β in data[φ] else np.nan
        for φ in phi_list
    ]

    # choose line style and marker fill based on β
    if β < 1.0:
        line_style = '--'
        facecolor = 'none'       # open markers
        edgecolor = active_colors[i]
    else:
        line_style = '-' 
        facecolor = active_colors[i]  # filled markers
        edgecolor = active_colors[i]

    # plot connecting line
    ax2.plot(
        phi_list, sigY_vs_phi,
        linestyle=line_style,
        color=active_colors[i],
        linewidth=1.0,
        alpha=0.9,
    )

    # scatter with colored face (or none) + black edge
    ax2.scatter(
        phi_list, sigY_vs_phi,
        marker=marker_styles[i],
        facecolors=facecolor,
        edgecolors=edgecolor,
        s=point_size,
        linewidths=1.0,
        alpha=0.9,
        label=rf'${β:.2f}$'
    )

    # —— draw a vertical dash‐line at the first φ > 0.66 ——
    phi_arr = np.array(phi_list)
    mask = (~np.isnan(sigY_vs_phi)) & (phi_arr > 0.66)
    if mask.any():
        # index of first valid φ > 0.66
        idx0 = np.nonzero(mask)[0][0]
        x0   = phi_arr[idx0]
        y0   = sigY_vs_phi[idx0]
        ymin, _  = ax2.get_ylim()
        # draw from current bottom of y‐axis up to the data point
        ax2.vlines(
            x0,
            ax2.get_ylim()[0],
            y0,
            linestyles='--',
            colors=active_colors[i],
            linewidth=1.0,
            alpha=0.8,
            zorder=3
        )


# --------------------------------------------
# Manually annotate the three drop-lines in ax2
# --------------------------------------------


# 4) now text in data coords, rotated 90°
ax2.text(
    0.674, 0.0001, r"$\textbf{monodisperse}$",
    rotation=90, va='center', ha='left',
    transform=ax2.transData,
    backgroundcolor='none',
    fontsize=labelsize-2
)
ax2.text(
    0.684, 0.00007, r"$\textbf{large~active}$",
    rotation=90, va='center', ha='left',
    transform=ax2.transData,
    backgroundcolor='none',
    fontsize=labelsize-2
)
ax2.text(
    0.704, 0.00007, r"$\textbf{small~active}$",
    rotation=90, va='center', ha='left',
    transform=ax2.transData,
    backgroundcolor='none',
    fontsize=labelsize-2
)




ax2.set_ylabel(r'$\sigma_{_Y}$', fontsize=fontsize+2)
ax2.set_xscale('linear')
ax2.xaxis.set_minor_locator(AutoMinorLocator(2))
ax2.tick_params(axis='x', which='major', labelsize=labelsize, length=4)
ax2.tick_params(axis='x', which='minor', length=2)
ax2.set_xlim(0.645, 0.725)

ax2.set_ylabel(r'$\sigma_{_Y}$', fontsize=fontsize+2)
ax2.set_yscale('log')
ax2.set_xlabel(r'$\phi$', fontsize=fontsize+2, labelpad=-2)
ax2.text(-0.15, 1.05, r"$\textbf{b}$", transform=ax2.transAxes,
         fontsize=fontsize, fontweight='bold')
ax2.set_ylim(1e-5, 2.5e-2)
ax2.legend(
    title=r"$\beta = R_p / R_a$",
    fontsize=labelsize,
    title_fontsize=labelsize,
    loc='upper left',
    frameon=False,
    ncol=3,
    borderpad=-0.2,
    labelspacing=0.1,
    handletextpad=-0.1,
    columnspacing=0.2
)
ax2.tick_params(axis='both', which='both', labelsize=labelsize)


# ---------------------------
# Panel (c): heatmap of σ_Y over φ–β plane
# ---------------------------
pcm = ax3.pcolormesh(φ_edges, β_edges, yield_matrix,
                     cmap='coolwarm_r', alpha=0.8, shading='auto')
ax3.set_xscale('linear')
ax3.set_yscale('log')
ax3.set_xlabel(r'$\phi$', fontsize=fontsize, labelpad=-2)
ax3.set_ylabel(r'$\beta = R_p / R_a$', fontsize=fontsize)
ax3.text(-0.15, 1.05, r"$\textbf{c}$", transform=ax3.transAxes,
         fontsize=fontsize, fontweight='bold')
cbar = fig.colorbar(pcm, ax=ax3, pad=0.03, shrink=0.8)
cbar.ax.tick_params(labelsize=labelsize)
#cbar.ax.set_ylabel(r'$\sigma_{_Y}$', rotation=0, labelpad=-22, fontsize=fontsize+2)
ax3.set_title(
    r'$\sigma_{_Y}$',
    pad=8,
    fontsize=fontsize+2,
    rotation=0,
    loc='center'
)
cbar.ax.yaxis.set_label_coords(1.50, 1.20)
ax3.set_xlim(0.65, 0.72)
ax3.set_ylim(0.49, 2.05)
ax3.text(0.055, 0.55, r"$\textbf{Fluid}$", transform=ax3.transAxes,
         fontsize=fontsize, fontweight='bold', rotation = 0)
ax3.text(0.65, 0.45, r"$\textbf{Glass}$", transform=ax3.transAxes,
         fontsize=fontsize, fontweight='bold')

# say you only want ticks at these φ‐values:
custom_phi_ticks = [0.66, 0.68, 0.70, 0.72]
ax3.set_box_aspect(1)
ax3.set_xticks(custom_phi_ticks)
ax3.set_xticklabels(
    [f"${φ:.2f}$" for φ in custom_phi_ticks],
    fontsize=labelsize,
    rotation=0,   # or e.g. 45 for tilted labels
    ha='center'   # or 'right' if you rotate
)

ticks = [0.002, 0.001]        # replace with your own
cbar.set_ticks(ticks)
cbar.set_ticklabels([f"${t}$" for t in ticks])  # or raw strings, LaTeX, etc.



target_sr = 1e-6
data_dir  = "../Fixed_Pe/shear_stress_fluctuations/active_passive/data"   # where your stats_phi_…_size_….csv live

# 2) build skew_matrix[i_beta, j_phi]
skew_matrix = np.full((len(beta_list), len(phi_list)), np.nan)
for i, β in enumerate(beta_list):
    for j, φ in enumerate(phi_list):
        fn = os.path.join(data_dir, f"stats_phi_{φ:.2f}_size_{β:.2f}.csv")
        if os.path.isfile(fn):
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
                            skew_matrix[i, j] = float(row[i_sk])
                        except ValueError:
                            skew_matrix[i, j] = np.nan
                        break

Phi_grid, Beta_grid = np.meshgrid(phi_list, beta_list)
# draw contour where skewness = 0.5
cs = ax3.contour(
    Phi_grid, Beta_grid, skew_matrix,
    levels=[0.5],              # the contour level you want
    colors='black',            # line color
    linestyles='--',           # dashed line
    linewidths=1.2,            # thickness
    alpha=0.9                  # optional transparency
)





# ──────────────────────────────────────────────────
# Load χₐ and χₚ from density_metrics_overall.csv, build Z_diff
# ──────────────────────────────────────────────────
script_dir = os.path.dirname(os.path.abspath(__file__))
metrics_csv = os.path.normpath(os.path.join(
    script_dir, '..', 'Fixed_Pe', 'density_fluctuations', 'density_metrics_overall.csv'
))

phis_set, betas_set = set(), set()
fluct = {'active':{}, 'passive':{}}

with open(metrics_csv, newline='') as f:
    reader = csv.DictReader(f)
    for row in reader:
        φ = float(row['phi'])
        β = float(row['size_ratio'])
        phis_set.add(φ)
        betas_set.add(β)
        fluct['active'][(φ,β)]  = float(row['fluct_act'])
        fluct['passive'][(φ,β)] = float(row['fluct_pas'])

# turn into sorted arrays
phis_all  = np.array(sorted(phis_set))
betas_all = np.array(sorted(betas_set))

# build passive(1/β) lookup
Z_pass_inv = np.full((len(betas_all), len(phis_all)), np.nan)
for i, β in enumerate(betas_all):
    invβ = 1.0/β
    j0   = int(np.argmin(np.abs(betas_all - invβ)))
    for j, φ in enumerate(phis_all):
        Z_pass_inv[i, j] = fluct['passive'].get((φ, betas_all[j0]), np.nan)

# compute difference Z_diff = χₐ(β) – χₚ(β⁻¹)
Z_diff = np.full_like(Z_pass_inv, np.nan)
for i, β in enumerate(betas_all):
    for j, φ in enumerate(phis_all):
        Z_diff[i,j] = fluct['active'].get((φ,β), np.nan) - Z_pass_inv[i,j]

# ──────────────────────────────────────────────────
# Panel f: plot Z_diff on ax6
# ──────────────────────────────────────────────────
pcm5 = ax5.pcolormesh(
    phis_all, betas_all, Z_diff,
    shading='auto', cmap='RdBu_r', alpha=0.8
)
ax5.set_title(r'$\chi_{a}(\beta)-\chi_{p}(\beta^{-1})$',
              fontsize=fontsize+2, pad=8)
ax5.set_xscale('linear')
ax5.set_yscale('log')
ax5.set_xlabel(r'$\phi$', fontsize=fontsize+2)
ax5.set_ylabel(r'$\beta=R_p/R_a$', fontsize=fontsize+2)

# ticks
beta_ticks  = np.arange(0.5, 2.01, 0.1)
beta_labels = [rf'${x:.1f}$' if x in (0.5,1.0,2.0) else '' for x in beta_ticks]
ax5.set_yticks(beta_ticks)
ax5.set_yticklabels(beta_labels, fontsize=labelsize)
ax5.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(0.1,1.0,0.1), numticks=100))
ax5.xaxis.set_minor_locator(AutoMinorLocator(5))
ax5.tick_params(axis='both', which='minor', direction='in', length=2, labelsize=labelsize)
ax5.tick_params(axis='x', which='major', labelsize=labelsize)

# match aspect ratio of other heatmaps
ax5.set_aspect(
    (phis_all.max()-phis_all.min())/
    (np.log10(betas_all.max())-np.log10(betas_all.min())),
    'box'
)

# colorbar and label
cbar5 = fig.colorbar(pcm5, ax=ax5, pad=0.03, shrink=0.8)
cbar5.ax.tick_params(labelsize=labelsize)
ax5.text(-0.15, 1.05, r"$\textbf{e}$",
         transform=ax5.transAxes,
         fontsize=fontsize, fontweight='bold')






# ---------------------------
# Ticks customization identical to original
# ---------------------------
beta_ticks = np.arange(0.5, 2.01, 0.1)
label_positions = [0.5, 1.0, 2.0]
beta_labels = [
    rf"${x:.1f}$" if any(np.isclose(x, pos, atol=1e-6) for pos in label_positions)
    else ""
    for x in beta_ticks
]



ax3.set_yticks(beta_ticks)
ax3.set_yticklabels(beta_labels, fontsize=labelsize)
ax3.xaxis.set_minor_locator(AutoMinorLocator(2))
# existing minor‑tick styling
ax3.tick_params(axis='both', which='minor', direction='in', length=2, labelsize=labelsize)
# ← Add this line to set the **major** x‑tick label size:
ax3.tick_params(axis='x', which='major', labelsize=labelsize)

ax5.set_yticks(beta_ticks)
ax5.set_yticklabels(beta_labels, fontsize=labelsize)
ax5.xaxis.set_minor_locator(AutoMinorLocator(2))
# existing minor‑tick styling
ax5.tick_params(axis='both', which='minor', direction='in', length=2, labelsize=labelsize)
# ← Add this line to set the **major** x‑tick label size:
ax5.tick_params(axis='x', which='major', labelsize=labelsize)








# … your imports and Herschel–Bulkley code above …

# ---------------------------
# Add at top: RDF plotting helper
# ---------------------------
def plot_rdf_panel(ax, phi):
    from matplotlib.ticker import AutoMinorLocator
    data_dir = "../Fixed_Pe/rdf/rdf_analysis/rdf_specific"
    beta_values = [0.5, 2.0]
    marker_size = 5

    # marker/color maps for β=0.5
    markers1 = { "rdf_total":"o","rdf_aa":"s","rdf_pp":"D","rdf_ap":"^" }
    colors1  = { "rdf_total":"#E0C5C5","rdf_aa":"#350C0C","rdf_pp":"#121241","rdf_ap":"#8D9F6D" }
    # marker/color maps for β=2.0
    markers2 = { "rdf_total":"o","rdf_aa":"D","rdf_pp":"s","rdf_ap":"^" }
    colors2  = { "rdf_total":"#E0C5C5","rdf_aa":"#121241","rdf_pp":"#350C0C","rdf_ap":"#8D9F6D" }
    labels   = { "rdf_total":r'$g$', "rdf_aa":r'$g_{AA}$', "rdf_pp":r'$g_{PP}$', "rdf_ap":r'$g_{AP}$' }

    ax.set_title(fr"$\phi={phi:.2f}$", loc='left', fontsize=labelsize+2, pad=0)
    for beta in beta_values:
        fn = f"pdf_phi{phi:.2f}_beta{beta:.2f}.csv"
        path = os.path.join(data_dir, fn)
        if not os.path.exists(path):
            raise FileNotFoundError(path)

        # load CSV
        r_vals, total, aa, pp, ap = [], [], [], [], []
        with open(path) as f:
            for row in csv.DictReader(f):
                r_vals.append(float(row['r']))
                total .append(float(row['rdf_total']))
                aa    .append(float(row['rdf_aa']))
                pp    .append(float(row['rdf_pp']))
                ap    .append(float(row['rdf_ap']))
        r = np.array(r_vals)
        data = {"rdf_total":np.array(total),"rdf_aa":np.array(aa),
                "rdf_pp":np.array(pp),"rdf_ap":np.array(ap)}

        # line/marker style based on β
        if beta == 0.5:
            ls, mfc, mew = '--','none',1.2
            mk_map, col_map = markers1, colors1
        else:
            ls, mfc, mew = '-', None, 0.8
            mk_map, col_map = markers2, colors2

        for key,y in data.items():
            # full line
            ax.plot(r, y, lw=1, linestyle=ls, color=col_map[key], alpha=0.85)
            # periodic markers + label
            ax.plot(r[::10], y[::10],
                    linestyle='', marker=mk_map[key], markersize=marker_size,
                    markerfacecolor=mfc or col_map[key],
                    markeredgecolor=col_map[key], markeredgewidth=mew,
                    alpha=0.85,
                    label=fr"{labels[key]}$,\beta={beta:.1f}$")

        # annotate AA and PP peaks
        for which,offset in [('rdf_aa',(0.08,-0.50)),('rdf_pp',(0.08,-0.05))]:
            idx = np.argmax(data[which])
            ax.annotate(labels[which],
                        xy=(r[idx], data[which][idx]),
                        xytext=(r[idx]+offset[0], data[which][idx]+offset[1]),
                        textcoords='data', fontsize=labelsize,
                        ha='center', arrowprops=dict(arrowstyle='->', lw=1.25))

    ax.set_xlabel(r'$r$', fontsize=fontsize)
    ax.set_ylabel(r'$\mathrm{RDF}$', fontsize=fontsize)
    ax.set_xlim(0.58,1.75)
    ax.tick_params(direction='in', labelsize=labelsize)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.grid(False)
    ax.legend(loc='upper center', 
                ncol=2, 
                frameon=False, 
                fontsize=labelsize,
                borderpad=-0.25,
                labelspacing=0.1,
                handletextpad=-0.5,
                columnspacing=0.2)

# ---------------------------
# In your figure‐build section, after panels (a),(b),(c):
# ---------------------------

# Panel (d): RDF at φ = φ_ac
plot_rdf_panel(ax4, phi_bd)
ax4.text(-0.05, 1.05, r"$\textbf{d}$", transform=ax4.transAxes,
         fontsize=fontsize, fontweight='bold')








# ---------------------------
# Finalize & save
# ---------------------------
plt.savefig('fig4.pdf', dpi=600)
plt.savefig('fig4.tif', dpi=600)
plt.savefig('fig4.png', dpi=600)
plt.show()
