import os
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

# ---------------------------
# Plot settings
# ---------------------------
plt.rcParams['text.usetex']    = True
plt.rcParams['font.family']    = 'Helvetica'
fontsize                        = 22
labelsize                       = 18

# ---------------------------
# Define input and output directories
# ---------------------------
data_dir   = "rdf_analysis/rdf_specific"
output_dir = "rdf_figures/rdf_specific"
os.makedirs(output_dir, exist_ok=True)

# ---------------------------
# Set φ and β values
# ---------------------------
phi         = 0.68
beta_values = [0.5, 2.0]
marker_size = 5

# ---------------------------
# Marker, color & label maps
# ---------------------------
markers = {
    "rdf_total": "o",  # circle
    "rdf_aa":    "s",  # square
    "rdf_pp":    "D",  # diamond
    "rdf_ap":    "^",  # triangle up
}
colors = {
    "rdf_total": "#E0C5C5",
    "rdf_aa":    "#350C0C",
    "rdf_pp":    "#121241",
    "rdf_ap":    "#8D9F6D",
}

# LaTeX-ready labels for each curve
labels = {
    "rdf_total": r'$g(r)$',
    "rdf_aa":    r'$g_{AA}(r)$',
    "rdf_pp":    r'$g_{PP}(r)$',
    "rdf_ap":    r'$g_{AP}(r)$',
}

# ---------------------------
# Create figure
# ---------------------------
fig, ax = plt.subplots(figsize=(12, 6))
fig.subplots_adjust(left=0.06, right=0.98, bottom=0.12, top=0.95)

# ---------------------------
# Loop over β and plot
# ---------------------------
for beta in beta_values:
    fname = f"pdf_phi{phi:.2f}_beta{beta:.2f}.csv"
    path  = os.path.join(data_dir, fname)
    if not os.path.exists(path):
        print(f"⚠️  Missing file: {path}, skipping β={beta}")
        continue

    # read columns into numpy arrays
    r_vals, total, aa, pp, ap = [], [], [], [], []
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            r_vals.append(float(row['r']))
            total .append(float(row['rdf_total']))
            aa    .append(float(row['rdf_aa']))
            pp    .append(float(row['rdf_pp']))
            ap    .append(float(row['rdf_ap']))

    r = np.array(r_vals)
    data = {
        "rdf_total": np.array(total),
        "rdf_aa":    np.array(aa),
        "rdf_pp":    np.array(pp),
        "rdf_ap":    np.array(ap),
    }

    # dash + open for β=0.5; solid + filled for β=2.0
    if beta == 0.5:
        ls, mfc, mew = '--', 'none', 1.2
    else:
        ls, mfc, mew =  '-', None, 0.8

    # plot each curve
    for key, y in data.items():
        ax.plot(r, y,
                label=fr"{labels[key]}, $\beta={beta:.1f}$",
                lw=1,
                linestyle=ls,
                marker=markers[key],
                markersize=marker_size,
                markerfacecolor=mfc,
                markeredgecolor=colors[key],
                markeredgewidth=mew,
                color=colors[key], alpha=0.85)
        



# small particles: 'rdf_aa'
idx_aa = np.argmax(data['rdf_aa'])
r_peak_aa = r[idx_aa]
y_peak_aa = data['rdf_aa'][idx_aa]
ax.annotate(
    r'$\mathrm{Small~particle}$',
    xy=(r_peak_aa, y_peak_aa),
    xytext=(r_peak_aa - 0.125, y_peak_aa + 0.75),
    textcoords='data',
    fontsize=labelsize,
    ha='left',
    arrowprops=dict(arrowstyle='->', lw=1.25)
)

# large particles: 'rdf_pp'
idx_pp = np.argmax(data['rdf_pp'])
r_peak_pp = r[idx_pp]
y_peak_pp = data['rdf_pp'][idx_pp]
ax.annotate(
    r'$\mathrm{Large~particle}$',
    xy=(r_peak_pp, y_peak_pp),
    xytext=(r_peak_pp + 0.05, y_peak_pp - 0.1),
    textcoords='data',
    fontsize=labelsize,
    ha='left',
    arrowprops=dict(arrowstyle='->', lw=1.25)
)


# ---------------------------
# Styling & legend
# ---------------------------
ax.set_xlabel(r'$r$', fontsize=fontsize)
ax.set_ylabel(r'$\mathrm{RDF}$', fontsize=fontsize)
ax.set_xlim(0.58, 1.75)
ax.tick_params(direction='in', which='both', labelsize=labelsize)
ax.xaxis.set_minor_locator(AutoMinorLocator(2))
ax.yaxis.set_minor_locator(AutoMinorLocator(2))
ax.grid(False)
ax.legend(loc='upper center', 
          fontsize=labelsize, 
          ncol=2, 
          frameon=False,
          handletextpad=0.2
          #title=r'$\beta=R_p / R_a$',  
          #title_fontsize=labelsize
)

# ---------------------------
# Save & show
# ---------------------------
outname = f"rdf_phi{phi:.2f}_beta_comparison.pdf"
savepath = os.path.join(output_dir, outname)
plt.savefig(savepath, dpi=600)
#outname = f"rdf_phi{phi:.2f}_beta_comparison.png"
outname = f"SI_fig1.png"
savepath = os.path.join(output_dir, outname)
plt.savefig(savepath, dpi=600)
plt.show()
plt.close(fig)

print(f"✅ Saved overlaid RDF plot to {savepath}")
