import os
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

# ---------------------------
# Plot settings
# ---------------------------
plt.rcParams['text.usetex'] = True
plt.rcParams['font.family'] = 'Helvetica'
fontsize  = 22
labelsize = 18

# ---------------------------
# Directories
# ---------------------------
data_dir   = "active_passive/data/static_structure_grouped"
output_dir = "static_structure_figures"
os.makedirs(output_dir, exist_ok=True)

# ---------------------------
# Parameters
# ---------------------------
phi         = 0.68
beta_values = [0.5, 2.0]
marker_size = 6

# ---------------------------
# Marker, color & label maps
# ---------------------------
markers1 = {
    "S_tot": "o",
    "S_AA":  "s",
    "S_PP":  "D",
    "S_AP":  "^",
}
colors1 = {
    "S_tot": "#545252",
    "S_AA":  "#4B0E0E",
    "S_PP":  "#0C0C36",
    "S_AP":  "#154A15",
}
markers2 = {
    "S_tot": "o",
    "S_PP":  "s",
    "S_AA":  "D",
    "S_AP":  "^",
}
colors2 = {
    "S_tot": "#545252",
    "S_PP":  "#4B0E0E",
    "S_AA":  "#0C0C36",
    "S_AP":  "#154A15",
}


labels = {
    "S_tot": r'$S_{\rm tot}(k)$',
    "S_AA":  r'$S_{AA}(k)$',
    "S_PP":  r'$S_{PP}(k)$',
    "S_AP":  r'$S_{AP}(k)$',
}

# ---------------------------
# Read routine
# ---------------------------
def read_S(path):
    k, S_tot, S_AA, S_PP, S_AP = [], [], [], [], []
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            k.append(float(row['k']))
            S_tot.append(float(row['S_TT']))
            S_AA.append(float(row['S_AA']))
            S_PP.append(float(row['S_PP']))
            S_AP.append(float(row['S_AP']))
    return (np.array(k), {
        "S_tot": np.array(S_tot),
        "S_AA":  np.array(S_AA),
        "S_PP":  np.array(S_PP),
        "S_AP":  np.array(S_AP),
    })

# ---------------------------
# Create figure
# ---------------------------
fig, ax = plt.subplots(figsize=(12,6))
fig.subplots_adjust(left=0.07, right=0.98, bottom=0.10, top=0.95)

for beta in beta_values:
    fname = f"S_grouped_phi{phi:.2f}_beta{beta:.2f}.csv"
    path  = os.path.join(data_dir, fname)
    if not os.path.exists(path):
        print(f"⚠️ Missing file {path}, skipping β={beta}")
        continue

    k, data = read_S(path)

    # style by β
    if beta == 0.5:
        ls, mfc, mew = '--', 'none', 1.5
    else:
        ls, mfc, mew =  '-', None, 0.8

    for key, Y in data.items():
        # 1) full line, no markers
        if beta == 0.5:
            ax.plot(
                k, Y,
                lw=1.2,
                linestyle=ls,
                color=colors1[key],
                alpha=0.85
            )
            # 2) marker‐only plot every 20th point
            ax.plot(
                k[::20], Y[::20],
                linestyle='None',
                marker=markers1[key],
                markersize=marker_size,
                markerfacecolor=mfc,
                markeredgecolor=colors1[key],
                markeredgewidth=mew,
                alpha=0.85,
                label=fr"{labels[key]}, $\beta={beta:.1f}$"
            )
        else:
            ax.plot(
                k, Y,
                lw=1.2,
                linestyle=ls,
                color=colors2[key],
                alpha=0.85
            )
            # 2) marker‐only plot every 20th point
            ax.plot(
                k[::20], Y[::20],
                linestyle='None',
                marker=markers2[key],
                markersize=marker_size,
                markerfacecolor=colors2[key], #mfc,
                markeredgecolor=colors2[key],
                markeredgewidth=mew,
                alpha=0.85,
                label=fr"{labels[key]}, $\beta={beta:.1f}$"
            )


# ---------------------------
# Annotate peaks (example for S_AA & S_PP)
# ---------------------------
for key, text, offset in [
    ("S_AA", r'$\mathrm{Small~particle}$', (-0.3, +0.20)),
    ("S_PP", r'$\mathrm{Large~particle}$', (0.75, -0.1)),
]:
    # using last-loaded data dict; if you want to annotate both betas separately, loop inside above
    arr = data[key]
    idx = np.argmax(arr)
    ax.annotate(
        text,
        xy=(k[idx], arr[idx]),
        xytext=(k[idx]+offset[0], arr[idx]+offset[1]),
        textcoords='data',
        fontsize=labelsize,
        ha='left',
        arrowprops=dict(arrowstyle='->', lw=1.25)
    )

# ---------------------------
# Styling & legend
# ---------------------------
ax.set_xlabel(r'$q$', fontsize=fontsize, labelpad=-5)
ax.set_ylabel(r'$S(q)$', fontsize=fontsize)
ax.set_xlim(0,4*np.pi)
ax.set_ylim(-0.05,2.2)
ax.tick_params(direction='in', which='both', labelsize=labelsize)
ax.xaxis.set_minor_locator(AutoMinorLocator(2))
ax.yaxis.set_minor_locator(AutoMinorLocator(2))
ax.grid(False)
ax.set_xticks([0, np.pi, 2*np.pi,  3*np.pi,  4*np.pi])
ax.set_xticklabels([r'$0$', r'$\pi$', r'$2\pi$', r'$3\pi$', r'$4\pi$'], fontsize=labelsize)


leg = ax.legend(
    loc='lower right',
    fontsize=labelsize,
    ncol=2,
    frameon=False,
    labelspacing=0.1,
    handletextpad=-0.2,
    columnspacing=0.2
    #title=r'$\beta = R_p/R_a$',   # uncomment if you want a title
    #title_fontsize=labelsize
)
# leg.get_title().set_fontstyle('italic')  # optional styling

# ---------------------------
# Save & show
# ---------------------------
out_pdf = os.path.join(output_dir, f"S_phi{phi:.2f}_beta_comparison.pdf")
out_png = os.path.join(output_dir, "SI_fig2.png")
plt.savefig(out_pdf, dpi=600)
plt.savefig(out_png, dpi=600)
plt.show()
plt.close(fig)

print(f"✅ Saved static‐structure overlay to\n   {out_pdf}\n   {out_png}")
