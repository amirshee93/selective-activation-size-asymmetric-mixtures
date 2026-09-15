#!/usr/bin/env python3
import os
import glob
import re
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import  FixedLocator, AutoMinorLocator, LogLocator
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
    """
    Fit the Herschel–Bulkley model and return σ_Y only if
      2) the relative 1σ error on σ_Y is below max_rel_error.
    Otherwise returns np.nan.
    """

    # 2) fit model, retrieving both popt and covariance
    popt, pcov = curve_fit(
        herschel_bulkley_model,
        sr, st,
        p0=[1e-4, 1.0, 0.5],
        bounds=([0, 0, 0], [np.inf, np.inf, 1])
    )

    sigma_Y, k, n = popt
    # standard error on sigma_Y
    sigma_Y_err = np.sqrt(np.diag(pcov))[0]

    # 3) enforce relative‐error threshold
    if sigma_Y > 0 and (sigma_Y_err / sigma_Y) < max_rel_error:
        return sigma_Y
    else:
        return np.nan

# ---------------------------
# CSV loader (no pandas)
# ---------------------------
def load_csv_arrays(fn):
    """Reads a CSV with headers 'shear_rate', 'sigma_xy_mean', returns two numpy arrays."""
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
ax4 = plt.subplot2grid((2, 3), (1, 0))  # (d)
ax5 = plt.subplot2grid((2, 3), (1, 1))  # (e)
ax6 = plt.subplot2grid((2, 3), (1, 2))  # (f)
fig.subplots_adjust(left=0.075, right=0.975,
                    bottom=0.09, top=0.99,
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



# ──────────────────────────────────────
# Panel (d): Excess Kurtosis vs β at γ̇ = 10⁻⁶
# ──────────────────────────────────────

shear_rate_to_plot = 1e-6
data_dir = "../Fixed_Pe/shear_stress_fluctuations/active_passive/data"   # ← fix this to your actual path!

style_axis(ax4)

# Dynamically discover the β‐values that you actually have CSVs for
# (we’ll scan the φ=phi_ac files as a proxy, but you could union over all φ)
beta_pattern = re.compile(rf"stats_phi_{phi_ac:.2f}_size_([0-9]+\.[0-9]+)\.csv")
beta_values = sorted({
    float(beta_pattern.search(fn).group(1))
    for fn in os.listdir(data_dir)
    if beta_pattern.search(fn)
})

for φ in (phi_ac, phi_bd, phi_ec, phi_fc):
    κ_excess = []
    for β in beta_values:
        fn = os.path.join(data_dir, f"stats_phi_{φ:.2f}_size_{β:.2f}.csv")
        k_val = np.nan
        if os.path.isfile(fn):
            with open(fn, newline='') as f:
                reader = csv.reader(f)
                header = next(reader)
                i_sr   = header.index("Shear Rate")
                i_kurt = header.index("Skewness")
                for row in reader:
                    # try to parse the shear‐rate
                    try:
                        sr = float(row[i_sr])
                    except ValueError:
                        continue
                    # use isclose rather than exact match
                    if np.isclose(sr, shear_rate_to_plot, rtol=1e-6, atol=1e-12):
                        try:
                            k_val = float(row[i_kurt]) #- 3.0
                        except ValueError:
                            k_val = np.nan
                        break
        κ_excess.append(k_val)

    sty = style[φ]
    ax4.scatter(
        beta_values, κ_excess,
        marker=sty['marker'],
        edgecolors=sty['color'],
        facecolors=sty['color'],
        s=point_size, linewidths=1.0, alpha=0.9
    )
    ax4.plot(
        beta_values, κ_excess,
        linestyle='-',
        color=sty['color'],
        linewidth=1.0, alpha=0.9,
    )

ax4.set_ylabel(r"$\mathcal{S}_{\sigma}(\dot{\gamma}=10^{-6})$", fontsize=fontsize+2, labelpad=2)
ax4.set_xlabel(r'$\beta = R_p / R_a$', fontsize=fontsize+2, labelpad=-2)
ax4.text(-0.15, 1.05, r"$\textbf{d}$", transform=ax4.transAxes,
         fontsize=fontsize, fontweight='bold')

ax4.set_xscale('log')
ax4.set_xlim(beta_values[0]*0.9, beta_values[-1]*1.1)
ax4.set_ylim(-0.3, 1.1)


beta_values = [0.5, 2.0, 0.54, 1.86, 0.96, 1.04]
# 3) shear rate of interest
target_sr = 1e-6

style_axis(ax5)

for i, β in enumerate(beta_values):
    skew_vs_phi = []
    for φ in phi_list:
        fn = os.path.join(data_dir, f"stats_phi_{φ:.2f}_size_{β:.2f}.csv")
        val = np.nan
        if os.path.isfile(fn):
            with open(fn, newline='') as f:
                reader = csv.reader(f)
                header = next(reader)
                i_sr = header.index("Shear Rate")
                i_sk = header.index("Skewness")
                for row in reader:
                    try:
                        sr = float(row[i_sr])
                    except:
                        continue
                    if np.isclose(sr, target_sr, atol=1e-12):
                        try:
                            val = float(row[i_sk])
                        except:
                            val = np.nan
                        break
        skew_vs_phi.append(val)

    # cycle markers/colors
    m = marker_styles[i % len(marker_styles)]
    c = active_colors[i]

    # choose dashed/open for β<1
    if β < 1.0:
        line_style = '--'
        facecolor = 'none'
    else:
        line_style = '-'
        facecolor = c
    # plot line
    ax5.plot(
        phi_list, skew_vs_phi,
        linestyle=line_style,
        color=active_colors[i],
        linewidth=1,
        alpha=0.9,
    )
    # scatter points
    ax5.scatter(
        phi_list, skew_vs_phi,
        marker=m,
        facecolors=facecolor,
        edgecolors=active_colors[i],
        s=point_size,
        linewidths=1,
        alpha=0.9,
        label=rf'${β:.2f}$'
    )


# labels & ticks
ax5.set_ylabel(r"$\mathcal{S}_{\sigma}(\dot{\gamma}=10^{-6})$", fontsize=fontsize+2, labelpad=2)
ax5.set_xlabel(r'$\phi$',     fontsize=fontsize+2, labelpad=-2)
ax5.text(-0.15, 1.05, r"$\textbf{e}$",
         transform=ax5.transAxes,
         fontsize=fontsize, fontweight='bold')

ax5.set_xscale('linear')
ax5.xaxis.set_minor_locator(AutoMinorLocator(2))
ax5.tick_params(axis='x', which='major', labelsize=labelsize, length=4)
ax5.tick_params(axis='x', which='minor', length=2)
ax5.set_xlim(0.645, 0.725)
ax5.set_yscale('linear')
# ax5.set_ylim(-2,2)  # if you want fixed limits


# ────────────────────────────────────────────────
# Panel (f): heatmap of Skewness over φ–β plane
# ────────────────────────────────────────────────

# 1) pick the shear rate of interest (same as panels d & e)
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

# 3) plot on ax6, just like ax3
ax6.set_box_aspect(1)
pcm = ax6.pcolormesh(
    φ_edges, β_edges, skew_matrix,
    cmap='coolwarm', shading='auto', alpha=0.8
)
ax6.set_xscale('linear')
ax6.set_yscale('log')
ax6.set_xlabel(r'$\phi$', fontsize=fontsize, labelpad=-2)
ax6.set_ylabel(r'$\beta = R_p / R_a$', fontsize=fontsize)
ax6.text(-0.15, 1.05, r"$\textbf{f}$", transform=ax6.transAxes,
         fontsize=fontsize, fontweight='bold')

ax6.text(0.055, 0.80, r"$\textbf{Fluid}$", transform=ax6.transAxes,
         fontsize=fontsize, fontweight='bold', rotation = 0)
ax6.text(0.65, 0.45, r"$\textbf{Glass}$", transform=ax6.transAxes,
         fontsize=fontsize, fontweight='bold')
# give the title 8 points of padding from the top of the axes:
ax6.set_title(
    r"$\mathcal{S}_{\sigma}(\dot{\gamma}=10^{-6})$",
    pad=8,                 # ← positive pad moves it away from the border
    fontsize=fontsize+2,
    loc='center'
)

# if it’s still too close to the figure edge, nudge the top margin:
fig.subplots_adjust(top=0.92)  # default is ~0.95



# 4) colorbar (matching style in c)
cbar = fig.colorbar(pcm, ax=ax6, pad=0.03, shrink=0.8)
cbar.ax.tick_params(labelsize=labelsize)
#cbar.ax.set_ylabel(r"$\mathcal{S}_{\sigma}$", rotation=0, labelpad=-12, fontsize=fontsize+2)
cbar.ax.yaxis.set_label_coords(1.50, 1.20)

# 5) same φ ticks as panel c
ax6.set_xlim(0.65, 0.72)
ax6.set_ylim(0.49, 2.05)
ax6.set_xticks(custom_phi_ticks)
ax6.set_xticklabels(
    [f"${φ:.2f}$" for φ in custom_phi_ticks],
    fontsize=labelsize
)

# build meshgrid of bin-centers
Phi_grid, Beta_grid = np.meshgrid(phi_list, beta_list)

# draw contour where skewness = 0.5
cs = ax6.contour(
    Phi_grid, Beta_grid, skew_matrix,
    levels=[0.5],              # the contour level you want
    colors='black',            # line color
    linestyles='--',           # dashed line
    linewidths=1.2,            # thickness
    alpha=0.9                  # optional transparency
)
# optionally label the contour
ax6.clabel(cs, fmt={0.5: r'$\mathcal{S}_\sigma=0.5$'},
           fontsize=labelsize, inline=True)


# if you want to set custom colorbar ticks:
# skew_ticks = [-1.0, 0.0, 1.0]
# cbar.set_ticks(skew_ticks)
# cbar.set_ticklabels([f"{t:.1f}" for t in skew_ticks])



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


ax1.set_xticks(beta_ticks)
ax1.set_xticklabels(beta_labels, fontsize=labelsize)
ax1.tick_params(axis='both', which='both', labelsize=labelsize)

ax4.set_xticks(beta_ticks)
ax4.set_xticklabels(beta_labels, fontsize=labelsize)
ax4.tick_params(axis='both', which='both', labelsize=labelsize)

for ax in (ax3, ax6):
    ax.set_yticks(beta_ticks)
    ax.set_yticklabels(beta_labels, fontsize=labelsize)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    # existing minor‑tick styling
    ax.tick_params(axis='both', which='minor', direction='in', length=2, labelsize=labelsize)
    # ← Add this line to set the **major** x‑tick label size:
    ax.tick_params(axis='x', which='major', labelsize=labelsize)

# ---------------------------
# Finalize & save
# ---------------------------
plt.savefig('fig4.pdf', dpi=300)
plt.savefig('fig4.png', dpi=300)
plt.show()
