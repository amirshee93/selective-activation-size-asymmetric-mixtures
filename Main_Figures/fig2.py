#!/usr/bin/env python3
import os
import glob
import re
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, AutoMinorLocator, LogLocator, LogFormatterSciNotation
from scipy.optimize import curve_fit
from matplotlib.colors import LogNorm

# ---------------------------
# Plot settings
# ---------------------------
plt.rcParams['text.usetex'] = True
plt.rcParams['font.family'] = 'Helvetica'
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
fontsize = 20
labelsize = 16
point_size = 50

fixed_phi = 0.69

# ---------------------------
# CSV loader (no pandas)
# ---------------------------
def load_csv_arrays(fn):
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

# -------------------------------------------------------------------
def fit_herschel_bulkley(sr, st):
    """
    Fit σ_xy = σY + k·sr^n to (sr, st).
    Returns (σY, σY_err, k, n, rel_err, ok_flag).
    """
    try:
        popt, pcov = curve_fit(
            herschel_bulkley_model,
            sr, st,
            p0=[1e-4, 1.0, 0.5],
            bounds=([0, 0, 0], [np.inf, np.inf, 1])
        )
        σY, k, n    = popt
        σY_err      = np.sqrt(np.diag(pcov))[0]
        rel_err     = σY_err / σY if σY > 0 else np.inf
        return σY, σY_err, k, n, rel_err, True
    except Exception:
        return np.nan, np.nan, np.nan, np.nan, np.nan, False
# -------------------------------------------------------------------


# ---------------------------
# Herschel-Bulkley model for yield stress extraction
# ---------------------------
def herschel_bulkley_model(sr, sigma_Y, k, n):
    return sigma_Y + k * sr**n

def compute_yield_stress(sr, st, max_rel_error=0.25):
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
        sigma_Y = float(popt[0])
        sigma_Y_err = float(np.sqrt(np.diag(pcov))[0])
        if sigma_Y > 0 and np.isfinite(sigma_Y_err) and (sigma_Y_err / sigma_Y) < max_rel_error:
            return sigma_Y
    except Exception:
        pass
    return np.nan

# ---------------------------
# Data discovery
# ---------------------------
data_dir = '../Fixed_phi/shear_stress'
all_files = glob.glob(os.path.join(data_dir, "shear_stress_nr_*_beta_*.csv"))


nr_list = sorted({
    round(float(re.search(r"nr_([0-9]+(?:\.[0-9]+)?)_beta", f).group(1)), 4)
    for f in all_files
})

beta_list = sorted({
    round(float(re.search(r"beta_([0-9]+(?:\.[0-9]+)?)\.csv$", f).group(1)), 4)
    for f in all_files
})


# ---------------------------
# Rebuild style dictionary based on parsed nr_list
# ---------------------------
markers = ['o', 's', 'D', '^', 'v', 'H']
style = {
    nr: {'marker': markers[i % len(markers)], 'color': f'C{i % 10}'}
    for i, nr in enumerate(nr_list)
}

# ---------------------------
# Load data into nested dict: data[number_ratio][β]
# ---------------------------
data = {nr: {} for nr in nr_list}
for f in all_files:
    mnr = re.search(r"nr_([0-9]+(?:\.[0-9]+)?)_beta", f)
    mβ = re.search(r"beta_([0-9]+(?:\.[0-9]+)?)\.csv$", f)
    if mnr and mβ:
        nr = round(float(mnr.group(1)), 4)
        β = round(float(mβ.group(1)), 4)
        data[nr][β] = load_csv_arrays(f)

# ---------------------------
# Build and store yield stress values
# ---------------------------
yield_matrix = np.full((len(beta_list), len(nr_list)), np.nan)
for i, beta in enumerate(beta_list):
    for j, nr in enumerate(nr_list):
        if beta in data[nr]:
            sr, st = data[nr][beta]
            yield_matrix[i, j] = compute_yield_stress(sr, st)

# ---------------------------
# Plot σ_xy vs β for selected nr_list
# ---------------------------
fig = plt.figure(figsize=(12, 7))
ax1 = plt.subplot2grid((2, 3), (0, 0))  # (a)
ax2 = plt.subplot2grid((2, 3), (0, 1))  # (b)
ax3 = plt.subplot2grid((2, 3), (0, 2))  # (c)
ax4 = plt.subplot2grid((2, 3), (1, 0))  # (d)
ax5 = plt.subplot2grid((2, 3), (1, 1))  # (e)
ax6 = plt.subplot2grid((2, 3), (1, 2))  # (f)
fig.subplots_adjust(left=0.075, right=0.98,
                    bottom=0.08, top=0.95,
                    wspace=0.35, hspace=0.35)

# Define styles for each β manually
beta_styles = {
    0.50: {'marker': '^', 'color': 'C2'},
    0.54: {'marker': 's', 'color': 'C3'},
    0.96: {'marker': 'o', 'color': 'C4'},
    1.04: {'marker': 'o', 'color': 'C4'},
    1.86: {'marker': 's', 'color': 'C3'},
    2.00: {'marker': '^', 'color': 'C2'},
}

# ← add this!
beta_selected = [0.50, 0.54, 0.96, 2.00, 1.86, 1.04]


selected_nr = [0.1, 0.5, 0.9]


# ---------------------------
# PDF loader for Panel (a)
# ---------------------------
def load_pdf_csv(fn):
    """
    Load a two-column CSV with headers "sigma_xy" and "pdf"
    Returns (sigma_xy_array, pdf_array)
    """
    data = np.genfromtxt(fn, delimiter=',', names=True)
    return data['sigma_xy'], data['pdf']


# ─────────────────────────────────────────────────────────────────────────────
# Panel (a): PDF of σ_xy at φ=0.69, for α ∈ selected_nr and β ∈ betas_merge
# ─────────────────────────────────────────────────────────────────────────────
from matplotlib.lines import Line2D

# reuse the same lists as panel (a)
selected_nr  = [0.1, 0.5, 0.9]
betas_merge  = [0.50, 2.00]
sr_target    = 1.0e-6
pdf_dir      = "../Fixed_phi/shear_stress_pdfs"


style_map = {
    (0.1, 0.50): {'marker': 's', 'color': 'darkblue'},
    (0.1, 2.00): {'marker': '^', 'color': 'black'},
    (0.5, 0.50): {'marker': 'o', 'color': 'darkred'},
    (0.5, 2.00): {'marker': 'o', 'color': 'darkred'},
    (0.9, 0.50): {'marker': '^', 'color': 'black'},
    (0.9, 2.00): {'marker': 's', 'color': 'darkblue'},
}


# now loop over β then α to plot each PDF
for β in betas_merge:
    for nr in selected_nr:
        #marker_pdf = style[nr]['marker']
        #color_pdf  = style[nr]['color']
        sty        = style_map[(nr, β)]
        marker_pdf = sty['marker']
        color_pdf  = sty['color']

        # build filename pattern for this (nr, β)
        pattern = os.path.join(
            pdf_dir,
            f"phi_nr_{nr:.2f}_size_{β:0>4.2f}_sr_{sr_target:.1e}.csv"
        )
        for fn in sorted(glob.glob(pattern)):
            x, pdf = load_pdf_csv(fn)

            # ←—— your open vs filled logic
            is_open    = (β < 1.0)
            line_style = '--' if is_open else '-'
            face_color = 'none' if is_open else color_pdf

            # 1) plot the curve (dashed for β<1, solid otherwise), no label
            ax1.loglog(
                x, pdf,
                linestyle=line_style,
                color=color_pdf,
                linewidth=1,
                alpha=0.8
            )

            # 2) plot markers only, with label
            ax1.loglog(
                x, pdf,
                linestyle='None',
                marker=marker_pdf,
                markevery=50,
                markerfacecolor=face_color,
                markeredgecolor=color_pdf,
                markersize=6,
                alpha=0.8,
                label=rf"${nr:.1f},\,{β:.1f}$"
            )


# styling (same as before)
ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.set_xlim(1e-5, 2.5e-3)
ax1.set_ylim(8e1,   1e5)
ax1.set_xlabel(r'$\sigma_{xy}$',                      fontsize=fontsize, labelpad=-5)
ax1.set_ylabel(r'$\mathrm{PDF}(\dot\gamma=10^{-6})$', fontsize=fontsize)
ax1.tick_params(labelsize=labelsize)
ax1.xaxis.set_minor_locator(LogLocator(base=10.0, subs=range(1,10), numticks=12))
ax1.tick_params(axis='x', which='minor', direction='in', length=2)

# panel label
ax1.text(-0.15, 1.05, r"$\textbf{a}$", transform=ax1.transAxes,
         fontsize=fontsize, fontweight='bold')


ax1.legend(
    title=r"$\alpha=N_a/N, \ \beta=R_p/R_a$",
    fontsize=labelsize,
    title_fontsize=labelsize,
    frameon=False,
    borderpad=-0.2,
    loc='upper left',
    ncol=2,
    labelspacing=0.1,
    handletextpad=-0.1,
    columnspacing=0.2
)





# -------------------------------------------------------------------
# Panel (c): merge β=0.50 (solid) and β=2.00 (dashed) on ax1 only
# -------------------------------------------------------------------
betas_merge     = [0.50, 2.00]
ax              = ax1
lab             = 'd'
max_rel_error   = 0.25

for beta in betas_merge:
    # decide whether to use open markers/dashed lines
    is_open    = (beta < 1.0)
    line_style = '--' if is_open else '-'

    for nr in selected_nr:
        if beta not in data[nr]:
            continue
        sr, st = data[nr][beta]
        #sty     = style[nr]
        sty        = style_map[(nr, beta)]
        #marker_pdf = sty['marker']
        #color_pdf  = sty['color']

        # 1) raw data markers (filled vs open)
        ax3.loglog(sr, st,
                  marker=sty['marker'],
                  linestyle='None',
                  markeredgecolor=sty['color'],
                  markerfacecolor=('none' if is_open else sty['color']),
                  markersize=6,
                  alpha=0.9,
                  label=rf"${nr:.1f},{beta:.1f}$")

        # 2) fit & extract HB params + error
        σY, σY_err, k, n, rel_err, ok = fit_herschel_bulkley(sr, st)
        if ok and rel_err < max_rel_error:
            # smooth HB‐fit line
            sr_fit = np.logspace(np.log10(sr.min()), np.log10(sr.max()), 150)
            st_fit = herschel_bulkley_model(sr_fit, σY, k, n)
            ax3.loglog(sr_fit, st_fit,
                      linestyle=line_style,
                      color=sty['color'],
                      linewidth=1.2,
                      alpha=0.9)
            '''
        else:
            # highlight bad fits (optional)
            ax1.loglog(sr, st,
                      marker='x',
                      linestyle='None',
                      color='gray',
                      markersize=6,
                      alpha=0.5)
        '''
# panel labeling & styling
ax3.set_ylim(1e-4, 3e-2)
ax3.set_xlabel(r"$\dot\gamma$",     fontsize=fontsize+2, labelpad=-2)
ax3.set_ylabel(r"$\langle\sigma_{xy}\rangle$",    fontsize=fontsize+2)
ax3.tick_params(axis='both', labelsize=labelsize, direction='in', which='both')
ax3.text(-0.15, 1.02, r"$\textbf{c}$",
        transform=ax3.transAxes,
        fontsize=fontsize, fontweight='bold')
ax3.legend(title=r"$\alpha=N_a/N, \beta=R_p/R_a$",
          fontsize=labelsize, title_fontsize=labelsize,
          frameon=False, borderpad=-0.2, loc='upper left',
          ncol=2, labelspacing=0.1,
          handletextpad=-0.1, columnspacing=0.2)



target_sr = 1e-6

def read_value(fn, key):
    with open(fn, newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        i_sr  = header.index("Shear Rate")
        i_val = header.index(key)
        for row in reader:
            try:
                if np.isclose(float(row[i_sr]), target_sr, atol=1e-12):
                    return float(row[i_val])
            except ValueError:
                continue
    return np.nan


# ---------------------------
# Skewness data for Panel (b)
# ---------------------------
data_skew = {}
stats_dir = "../Fixed_phi/shear_stress_fluctuations"
pattern   = re.compile(r"nr_([0-9]+(?:\.[0-9]+)?)_size_([0-9]+(?:\.[0-9]+)?)")
for fn in glob.glob(os.path.join(stats_dir, "stats_nr_*.csv")):
    m = pattern.search(fn)
    if not m: continue
    α = float(m.group(1))
    β = float(m.group(2))
    data_skew[(α, β)] = read_value(fn, "Skewness")
α_list_skew = np.round(np.arange(0.1, 1.0, 0.1), 2)



# ————— Panel (b): skewness vs α for fixed β —————
for β in beta_selected:
    skews = [ data_skew.get((α, β), np.nan) for α in α_list_skew ]
    sty       = beta_styles.get(β, {'marker':'o','color':'k'})
    is_open   = β < 1.0
    line_style= '--' if is_open else '-'
    facecol   = 'none' if is_open else sty['color']

    ax2.plot (α_list_skew, skews,
              linestyle=line_style,
              color=sty['color'],
              linewidth=1.0, alpha=0.9)
    ax2.scatter(α_list_skew, skews,
                marker=sty['marker'],
                edgecolors=sty['color'],
                facecolors=facecol,
                s=point_size, alpha=0.9,
                label=rf"${β:.2f}$")

ax2.set_xlim(0.05, 0.95)
ax2.set_ylim(-0.25, 1.85)
ax2.xaxis.set_minor_locator(AutoMinorLocator(2))
ax2.yaxis.set_minor_locator(AutoMinorLocator(5))
ax2.set_xlabel(r"$\alpha=N_a/N$",            fontsize=fontsize+2)
ax2.set_ylabel(r"$\mathcal{S}_{\sigma}(\dot\gamma=10^{-6})$", fontsize=fontsize+2)
ax2.legend(title=r"$\beta=R_p/R_a$",
           fontsize=labelsize, title_fontsize=labelsize,
           frameon=False, loc='upper left', ncol=2,
           borderpad=-0.2, labelspacing=0.1,
           handletextpad=-0.1, columnspacing=0.2)
ax2.text(-0.15, 1.02, r"$\textbf{b}$",
         transform=ax2.transAxes,
         fontsize=fontsize, fontweight='bold')
ax2.tick_params(axis='both', which='both',
                labelsize=labelsize, direction='in',
                top=False, right=False)

major_xticks = np.arange(0.1, 1.0, 0.2)
ax2.set_xticks(major_xticks)
ax2.set_xticklabels([rf"${x:.1f}$" for x in major_xticks], fontsize=labelsize)







selected_nr = [0.1, 0.3, 0.5, 0.7, 0.9]

# ─── manual style for σ_Y vs β series ───
nr_styles = {
    0.1: {'marker': 'o', 'color': 'navy'},
    0.3: {'marker': 's', 'color': 'darkorange'},
    0.5: {'marker': 'D', 'color': 'darkgreen'},
    0.7: {'marker': '^', 'color': 'purple'},
    0.9: {'marker': 'H', 'color': 'maroon'},
}

# Panel (d): σ_Y vs β for selected α (same style as ax1)
for nr in selected_nr:
    if nr in nr_list:
        j = nr_list.index(nr)
        sigY_vs_beta = yield_matrix[:, j]
        #sty = style[nr]  # 💡 Set style here
        sty = nr_styles[nr]

        # Scatter points (with label for legend)
        ax4.scatter(beta_list, sigY_vs_beta,
                    marker=sty['marker'],
                    edgecolors=sty['color'],
                    facecolors=sty['color'],
                    s=point_size, linewidths=1.0, alpha=0.9,
                    label=f"${nr:.1f}$")

        # Line connecting the points (no label)
        ax4.plot(beta_list, sigY_vs_beta,
                 linestyle='-', color=sty['color'],
                 linewidth=1.0, alpha=0.9)

    # 2) find where σY is defined
    mask_valid = ~np.isnan(sigY_vs_beta)
    βs_valid = np.array(beta_list)[mask_valid]
    σs_valid = sigY_vs_beta[mask_valid]



    # 3) draw drop‐lines if the data doesn't span the full β‐range
    if βs_valid.size > 0:
        y_min = 0.00001 # ax4.get_ylim()[0] - 0.00001

        # at the first valid β
        if βs_valid[0] > beta_list[0]:
            ax4.vlines(βs_valid[0], y_min, σs_valid[0],
                       linestyles='--', colors=sty['color'],
                       linewidth=1.0, alpha=0.8)

        # at the last valid β
        if βs_valid[-1] < beta_list[-1]:
            ax4.vlines(βs_valid[-1], y_min, σs_valid[-1],
                       linestyles='--', colors=sty['color'],
                       linewidth=1.0, alpha=0.8)


        # vertical dashed line from the last point, for β = 1.86 and 2.00
        # inside your for‐loop, after plotting each series…

ax4.set_xscale('log')
ax4.set_yscale('log')
#ax4.set_ylim(0.0001, 0.002)
ax4.set_xlim(0.48, 2.1)           # Example: customize as needed
ax4.set_ylim(1e-5, 1.5e-3)           # Example: log-scale limits

ax4.set_xlabel(r'$\beta=R_p/R_a$', fontsize=fontsize, labelpad=-2)
ax4.set_ylabel(r'$\sigma_Y$', fontsize=fontsize)
ax4.legend(title=r"$\alpha=N_a/N$", 
           fontsize=labelsize, 
           title_fontsize=labelsize, 
           frameon=False, 
           loc='lower left',
           borderpad=-0.2, 
           ncol=1,
           labelspacing=0.1,
           handletextpad=-0.1,
           columnspacing=0.2)
ax4.tick_params(axis='both', which='both', labelsize=labelsize)

# Custom beta ticks and labels (log-x)
beta_ticks = np.arange(0.5, 2.01, 0.1)
label_positions = [0.5, 1.0, 2.0]
beta_labels = [
    rf"${x:.1f}$" if any(np.isclose(x, pos, atol=1e-6) for pos in label_positions)
    else ""
    for x in beta_ticks
]

ax4.set_xticks(beta_ticks)
ax4.set_xticklabels(beta_labels, fontsize=labelsize)
ax4.tick_params(axis='x', which='both', direction='in', length=4, labelsize=labelsize)
# Annotate panel label
ax4.text(-0.2, 1.02, r"$\textbf{d}$", transform=ax4.transAxes,
         fontsize=fontsize, fontweight='bold')








# right before your Panel (e) loop
#nr_list = np.round(np.arange(0.0, 1.01, 0.2), 2)   # [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

# then your existing code:
for beta in beta_selected:
    if beta not in beta_list:
        continue

    # find the row in yield_matrix
    i = beta_list.index(beta)
    sigY_vs_nr = yield_matrix[i, :]

    # filter to α between 0.1 and 0.9
    nr_arr = np.array(nr_list)
    mask = (nr_arr >= 0.1) & (nr_arr <= 0.9)
    αs = nr_arr[mask]
    σs = sigY_vs_nr[mask]

    # styling
    sty       = beta_styles[beta]
    is_open   = beta < 1.0
    edge_color = sty['color']
    face_color = 'none' if is_open else sty['color']
    line_style = '--'  if is_open else '-'

    # scatter
    ax5.scatter(αs, σs,
                marker=sty['marker'],
                edgecolors=edge_color,
                facecolors=face_color,
                s=point_size,
                alpha=0.9,
                label=f"${beta:.2f}$")

    # line
    ax5.plot(αs, σs,
             linestyle=line_style,
             color=sty['color'],
             linewidth=1.0,
             alpha=0.9)
    

    # —————— draw the two vertical “drop‐lines” ——————
    mask_valid = ~np.isnan(σs)
    αs_valid   = np.array(αs)[mask_valid]
    σs_valid   = np.array(σs)[mask_valid]
    y_min      = 0.00001 #ax5.get_ylim()[0]

    if αs_valid.size:
        if αs_valid[0] > αs[0]:
            ax5.vlines(αs_valid[0], y_min, σs_valid[0],
                       linestyles='--', colors=sty['color'],
                       linewidth=1.0, alpha=0.8)
        if αs_valid[-1] < αs[-1]:
            ax5.vlines(αs_valid[-1], y_min, σs_valid[-1],
                       linestyles='--', colors=sty['color'],
                       linewidth=1.0, alpha=0.8)
            


major_xticks = np.arange(0.1, 1.0, 0.2)
ax5.set_xticks(major_xticks)
ax5.set_xticklabels([rf"${x:.1f}$" for x in major_xticks], fontsize=labelsize)

# optionally, keep your minor ticks as well
ax5.xaxis.set_minor_locator(AutoMinorLocator(2))



ax5.set_ylabel(r'$\sigma_Y$', fontsize=fontsize+2)
ax5.set_xlabel(r'$\alpha=N_a/N$', fontsize=fontsize+2, labelpad=-2)
ax5.set_yscale('log')
ax5.tick_params(axis='both',labelsize=labelsize, direction='in',
                   which='both', top=False, right=False)
ax5.yaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=10))
ax5.set_xlim(0.05, 0.95)
ax5.set_ylim(0.00001, 0.0015)
ax5.legend(title=r"$\beta=R_p/R_a$", 
           fontsize=labelsize, 
           title_fontsize=labelsize, 
           frameon=False, 
           loc='lower right', 
           ncol=2,
           labelspacing=0.1,
           handletextpad=-0.1,
           columnspacing=0.2)

ax5.text(-0.15, 1.02, r"$\textbf{e}$", transform=ax5.transAxes,
         fontsize=fontsize, fontweight='bold')




# ---------------------------
# Panel (f): Heatmap of σ_Y over α–β plane
# ---------------------------

# Reuse: alpha_edges, beta_edges already defined above
# Use: yield_matrix computed previously with shape (len(beta_list), len(nr_list))

# Compute safe log-normalization range

# Recompute α–β edges for ax6
def compute_edges(vals):
    vals = np.array(vals)
    if len(vals) == 1:
        delta = 0.05 * vals[0] if vals[0] != 0 else 0.05
        return np.array([vals[0] - delta, vals[0] + delta])
    else:
        mids = (vals[:-1] + vals[1:]) / 2
        first = vals[0] - (vals[1] - vals[0]) / 2
        last = vals[-1] + (vals[-1] - vals[-2]) / 2
        return np.concatenate([[first], mids, [last]])

#alpha_edges = compute_edges(nr_list)
#beta_edges = compute_edges(beta_list)

# filter α to [0.1, 0.9]
α_all = np.array(nr_list)
mask = (α_all >= 0.1) & (α_all <= 0.9)
α_plot = α_all[mask]                # filtered α values
yield_sub = yield_matrix[:, mask]   # corresponding columns

# recompute edges
alpha_edges = compute_edges(α_plot)
beta_edges  = compute_edges(beta_list)


# recompute edges for filtered α
alpha_edges = compute_edges(α_plot)
beta_edges  = compute_edges(beta_list)

valid_values = yield_matrix[np.isfinite(yield_matrix) & (yield_matrix > 0)]
if valid_values.size > 0:
    vmin, vmax = valid_values.min(), valid_values.max()
else:
    vmin, vmax = 1e-6, 1e-3  # fallback

norm_yield = LogNorm(vmin=vmin, vmax=vmax)

# Plot pcolormesh
ax6.grid(False)
ax6.set_box_aspect(1)
pcm_yield = ax6.pcolormesh(alpha_edges, beta_edges, yield_sub,
                           cmap='magma_r', shading='auto', alpha = 0.9, norm=norm_yield)







# annotate fluid / glass
# you can tweak the coordinates (in data‐space) to fit your data
ax6.text(0.6, 1.8, r'$\textbf{Fluid}$',
         fontsize=labelsize, fontweight='bold',
         ha='center', va='center',
         color='black',   # or 'black' depending on colormap
         transform=ax6.transData)

ax6.text(0.5, 0.9, r'$\textbf{Glass}$',
         fontsize=labelsize, fontweight='bold',
         ha='center', va='center',
         color='white',
         transform=ax6.transData)



# Axis scales and labels

major_xticks = np.arange(0.1, 1.0, 0.2)
ax6.xaxis.set_major_locator(FixedLocator(major_xticks))
ax6.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, pos: rf"${x:.1f}$"))
ax6.xaxis.set_minor_locator(AutoMinorLocator(2))

#ax6.set_xscale('linear')
ax6.set_yscale('log')
ax6.set_xlabel(r'$\alpha=N_a/N$', fontsize=fontsize+2)
ax6.set_ylabel(r'$\beta = R_p / R_a$', fontsize=fontsize+2)
ax6.tick_params(axis='both', which='both', direction='in', labelsize=labelsize)

# Optional: custom β ticks and labels
custom_beta_ticks = [0.5, 1.0, 2.0]
ax6.set_yticks(custom_beta_ticks)
ax6.set_yticklabels([f"${b:.1f}$" for b in custom_beta_ticks], fontsize=labelsize)

# Annotate panel label
ax6.text(-0.2, 1.02, r"$\textbf{f}$", transform=ax6.transAxes,
         fontsize=fontsize, fontweight='bold')

# Add colorbar
cbar6 = fig.colorbar(pcm_yield, ax=ax6, pad=0.02, shrink=0.8)
#cbar6.ax.tick_params(labelsize=labelsize)
ax6.set_title(r'$\sigma_Y$', fontsize=fontsize+2)

#cbar6.ax.yaxis.set_label_coords(1.5, 1.20)

#manual_ticks = [1e-5, 1e-4, 1e-3]  # Adjust as needed
#manual_labels = [r"$10^{-5}$", r"$10^{-4}$", r"$10^{-3}$"]
cbar6.ax.tick_params(labelsize=labelsize)
#cbar6.set_ticks(manual_ticks)
#cbar6.set_ticklabels(manual_labels)


# Custom beta ticks and labels (for y-axis)
beta_ticks = np.arange(0.5, 2.01, 0.1)
label_positions = [0.5, 1.0, 2.0]
beta_labels = [
    rf"${x:.1f}$" if any(np.isclose(x, pos, atol=1e-6) for pos in label_positions)
    else ""
    for x in beta_ticks
]

ax6.set_yticks(beta_ticks)
ax6.set_yticklabels(beta_labels, fontsize=labelsize)


# 1) build a skewness matrix over the same grid as yield_sub
skew_sub = np.full_like(yield_sub, np.nan)
for i, β in enumerate(beta_list):
    for j, α in enumerate(α_plot):
        skew_sub[i, j] = data_skew.get((α, β), np.nan)

# 2) make a mesh of the (α,β) points
A, B = np.meshgrid(α_plot, beta_list)

# 3) draw the contour at skewness = 0.5
cs = ax6.contour(
    A, B, skew_sub,
    levels=[0.5],
    colors='black',
    linestyles='--',
    linewidths=1.5
)

# 4) label the contour line
#ax6.clabel(cs, fmt={0.5: r'$\mathcal{S}_\sigma=0.5$'}, fontsize=labelsize)







plt.savefig('fig2.pdf', dpi=600)
plt.savefig('fig2.tif', dpi=600)
plt.savefig('fig2.png', dpi=600)
plt.show()