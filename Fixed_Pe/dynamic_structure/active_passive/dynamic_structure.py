#!/usr/bin/env python3
import os
import re
import glob
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator

# -----------------------------
# Parameters
# -----------------------------
DATA_DIR     = "data"
trace_phi    = 0.69                      # φ for the time‐series panel
select_betas = [0.5, 0.54, 0.96, 2.00, 1.86, 1.04]
N_particles  = 1000.0

# -----------------------------
# Discover φ, β and map files
# -----------------------------
pattern = os.path.join(DATA_DIR, "Fs_chi4_phi*_beta*.csv")
fnames  = glob.glob(pattern)

phi_vals  = set()
beta_vals = set()
file_map  = {}

for f in fnames:
    m = re.search(r"phi([0-9]+\.[0-9]+)_beta([0-9]+\.[0-9]+)", f)
    if not m:
        continue
    φ = float(m.group(1))
    β = float(m.group(2))
    phi_vals.add(φ)
    beta_vals.add(β)
    file_map[(φ, β)] = f

phi_vals  = sorted(phi_vals)
beta_vals = sorted(beta_vals)

# -----------------------------
# Styling
# -----------------------------
plt.rcParams['text.usetex']     = True
plt.rcParams['font.family']     = 'Helvetica'
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
labelsize = 18
fontsize  = 20
cbar_font = 16
COLORMAP  = 'coolwarm_r'

# -----------------------------
# Build χ₄_max matrix (for heatmap)
# -----------------------------
chi4_max = np.full((len(phi_vals), len(beta_vals)), np.nan)
for i, φ in enumerate(phi_vals):
    for j, β in enumerate(beta_vals):
        f = file_map.get((φ, β))
        if f:
            data = np.loadtxt(f, delimiter=',', skiprows=1)
            chi4_max[i, j] = np.max(data[:, 4]) / N_particles
        else:
            print(f"Warning: no data for φ={φ}, β={β}")

# -----------------------------
# Prepare β ticks & labels
# -----------------------------
beta_ticks     = np.arange(beta_vals[0], beta_vals[-1] + 0.1, 0.1)
label_positions= [0.5, 1.0, 2.0]
beta_labels    = [
    f"{b:.1f}" if any(np.isclose(b, pos, atol=1e-6) for pos in label_positions)
    else ""
    for b in beta_ticks
]

# -----------------------------
# Plot panels
# -----------------------------
fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(12, 5))

for label, ax in zip((r'$\textbf{a}$', r'$\textbf{b}$'), (ax1, ax2)):
    ax.text(
        -0.1,    # x in axis coords (left of panel)
        1.05,    # y in axis coords (above panel)
        label, 
        transform=ax.transAxes,
        fontsize=20,
        fontweight='bold',
        va='top',
        ha='right'
    )


# — Left: χ₄/N vs t at φ=trace_phi, open markers for β<1
styles = {
    0.5:  dict(color="grey", marker='D', linestyle='--'),
    0.54: dict(color='darkorange',marker='^', linestyle='--'),
    0.96: dict(color='darkred', marker='o', linestyle='--'),
    2.00: dict(color= "grey",     marker='D', linestyle='-'),
    1.86: dict(color='darkorange',    marker='^', linestyle='-'),
    1.04: dict(color='darkred',   marker='o', linestyle='-'),
}

ax1.set_xscale('log')
for β in select_betas:
    f = file_map.get((trace_phi, β))
    if not f:
        continue
    data = np.loadtxt(f, delimiter=',', skiprows=1)
    t   = data[:, 0]
    chi = data[:, 4] / N_particles

    style = styles[β]
    # decide facecolor
    face = 'none' if β < 1.0 else style['color']

    ax1.plot(
        t, chi,
        label=fr"${β}$",
        color=style['color'],
        marker=style['marker'],
        linestyle=style['linestyle'],
        markersize=6,
        linewidth=1.5,
        markerfacecolor=face,
        markeredgecolor=style['color'],
    )

ax1.set_xlabel(r"$t$",               fontsize=labelsize)
ax1.set_ylabel(r"$\chi_4(t)/N$",     fontsize=labelsize)
ax1.tick_params(labelsize=labelsize)
ax1.legend(
    title=r'$\beta$',        # or whatever text you like
    title_fontsize=labelsize,
    fontsize=labelsize,
    ncol=2,
    frameon=False
)

ax1.grid(False)
ax1.set_title(fr"$\phi={trace_phi}$", fontsize=fontsize, pad=-30)


# — Right: heatmap with φ→x, β→y
Phi, Beta = np.meshgrid(phi_vals, beta_vals)
Z         = chi4_max.T

pcm = ax2.pcolormesh(
    Phi, Beta, Z,
    shading='auto',
    cmap=COLORMAP,
    alpha=0.9
)
ax2.set_yscale('log')
ax2.set_yticks(beta_ticks)
ax2.set_yticklabels([fr'${lbl}$' if lbl else '' for lbl in beta_labels], fontsize=labelsize)
ax2.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(0.1,1.0,0.1), numticks=100))

major_xticks = phi_vals[::max(len(phi_vals)//4, 1)]
ax2.set_xticks(major_xticks)
ax2.set_xticklabels([fr"${v:.2f}$" for v in major_xticks], fontsize=labelsize)

ax2.set_xlabel(r"$\phi$",    fontsize=labelsize)
ax2.set_ylabel(r"$\beta$",   fontsize=labelsize)
ax2.tick_params(labelsize=labelsize)
ax2.set_title(r"$\chi_{4}^{\max}/N$", fontsize=fontsize)

cbar = fig.colorbar(pcm, ax=ax2, pad=0.02)
cbar.ax.tick_params(labelsize=cbar_font)

fig.savefig('dynamic_structure.pdf', dpi=600)
fig.savefig('dynamic_structure.png', dpi=600)
plt.show()
