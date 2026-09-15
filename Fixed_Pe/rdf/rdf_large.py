import os
import re
import csv
import matplotlib.pyplot as plt
from collections import defaultdict

# ---------------------------
# Plot settings
# ---------------------------
plt.rcParams['text.usetex']     = True
plt.rcParams['font.family']     = 'Helvetica'
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
fontsize   = 20   # title and annotations
labelsize  = 16   # axis labels & ticks
point_size = 50   # marker area in points²
line_width = 2    # line width

# ---------------------------
# Directories
# ---------------------------
data_dir   = "rdf_analysis/rdf_specific"
output_dir = "rdf_figures"
os.makedirs(output_dir, exist_ok=True)

# ---------------------------
# Auto-detect available φ–β combinations
# ---------------------------
pattern   = re.compile(r"ensemble_pdf_phi(?P<phi>[\d\.]+)_beta(?P<beta>[\d\.]+)\.csv")
available = defaultdict(set)  # φ → set of β

for fn in os.listdir(data_dir):
    m = pattern.match(fn)
    if m:
        phi  = float(m.group("phi"))
        beta = float(m.group("beta"))
        available[phi].add(beta)

# ---------------------------
# Panel & mapping definitions
# ---------------------------
phi_left     = 0.68                   # φ for left panel
phi_overlays = [0.68, 0.70]           # only these two on the right panel

beta_pp = 0.5
beta_aa = 2.0

marker_map = {0.5: 's', 2.0: '^'}
color_map  = {0.68: 'darkgreen', 0.70: 'darkblue'}

# ---------------------------
# Create figure
# ---------------------------
fig = plt.figure(figsize=(12, 6))
ax1 = plt.subplot2grid((1, 2), (0, 0))  # (a)
ax2 = plt.subplot2grid((1, 2), (0, 1))  # (b)
fig.subplots_adjust(left=0.075, right=0.975,
                    bottom=0.08, top=0.95,
                    wspace=0.35, hspace=0.35)

# ---------------------------
# Left panel: φ = phi_left, loop over all available β
# ---------------------------
for beta in sorted(available.get(phi_left, [])):
    path = os.path.join(data_dir,
                        f"ensemble_pdf_phi{phi_left}_beta{beta}.csv")
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        r_vals, aa_vals, pp_vals = zip(*[
            (float(row['r']),
             float(row['rdf_aa']),
             float(row['rdf_pp']))
            for row in reader
        ])
    m = marker_map.get(beta, 'o')
    ms = point_size**0.5

    ax1.plot(r_vals, pp_vals,
             label=fr"$PP,\ \beta={beta}$",
             color='black', lw=line_width, linestyle='--',
             marker=m, mfc='none', markersize=ms)
    ax1.plot(r_vals, aa_vals,
             label=fr"$AA,\ \beta={beta}$",
             color='darkred', lw=line_width, linestyle='-',
             marker=m, markersize=ms)

ax1.set_title(rf"$\phi = {phi_left}$", fontsize=fontsize)
ax1.set_xlim(0.5, 2.0)
ax1.set_xlabel(r"$r$", fontsize=labelsize)
ax1.set_ylabel(r"$g(r)$", fontsize=labelsize)
ax1.tick_params(axis='both', labelsize=labelsize)
ax1.legend(fontsize=labelsize*0.9,
           title=r"$\mathrm{Contact},\,\beta$",
           title_fontsize=labelsize,
           loc='upper right')

# ---------------------------
# Right panel: AA for β=0.5 and PP for β=2.0 at φ = 0.68 & 0.70
# ---------------------------
for φ in phi_overlays:
    # AA from beta_pp file
    if beta_pp in available.get(φ, ()):
        aa_path = os.path.join(data_dir,
                               f"ensemble_pdf_phi{φ}_beta{beta_pp}.csv")
        with open(aa_path, newline='') as f:
            reader = csv.DictReader(f)
            r_aa, aa_vals = zip(*[
                (float(row['r']), float(row['rdf_aa']))
                for row in reader
            ])
        col = color_map[φ]
        m_aa = marker_map[beta_pp]
        ms   = point_size**0.5
        ax2.plot(r_aa, aa_vals,
                 label=fr"$AA,\ \phi={φ:.2f},\ \beta={beta_pp}$",
                 color=col, lw=line_width, linestyle='-',
                 marker=m_aa, markersize=ms)

    # PP from beta_aa file
    if beta_aa in available.get(φ, ()):
        pp_path = os.path.join(data_dir,
                               f"ensemble_pdf_phi{φ}_beta{beta_aa}.csv")
        with open(pp_path, newline='') as f:
            reader = csv.DictReader(f)
            r_pp, pp_vals = zip(*[
                (float(row['r']), float(row['rdf_pp']))
                for row in reader
            ])
        col = color_map[φ]
        m_pp = marker_map[beta_aa]
        ms   = point_size**0.5
        ax2.plot(r_pp, pp_vals,
                 label=fr"$PP,\ \phi={φ:.2f},\ \beta={beta_aa}$",
                 color=col, lw=line_width, linestyle='--',
                 marker=m_pp, mfc='none', markersize=ms)

ax2.set_title(
    rf"$AA(\beta={beta_pp}),\ PP(\beta={beta_aa})$",
    fontsize=fontsize
)
ax2.set_xlim(1.4, 1.6)
ax2.set_xlabel(r"$r$", fontsize=labelsize)
ax2.set_ylabel(r"$g(r)$", fontsize=labelsize)
ax2.tick_params(axis='both', labelsize=labelsize)
ax2.legend(fontsize=labelsize*0.9,
           title=r"$\mathrm{Contact\ type},\,\phi$",
           title_fontsize=labelsize,
           loc='upper right')

# Panel labels
ax1.text(-0.05, 1.035, r"$\mathbf{a}$",
         transform=ax1.transAxes,
         fontsize=fontsize, fontweight='bold')
ax2.text(-0.05, 1.035, r"$\mathbf{b}$",
         transform=ax2.transAxes,
         fontsize=fontsize, fontweight='bold')

# ---------------------------
# Save & show
# ---------------------------
plt.tight_layout()
outname = "rdf_two_phi_panels.png"
plt.savefig(os.path.join(output_dir, outname), dpi=300)
plt.show()
plt.close(fig)
print(f"✅ Saved combined two-panel figure as {outname}")
