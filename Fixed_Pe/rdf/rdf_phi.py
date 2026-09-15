import os
import csv
import matplotlib.pyplot as plt

# ---------------------------
# Plot settings
# ---------------------------
plt.rcParams['text.usetex']     = True
plt.rcParams['font.family']     = 'Helvetica'
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
fontsize   = 20       # for title/annotation
labelsize  = 16       # for axis labels & ticks
point_size = 50       # marker area in points²
line_width = 2

# Define input and output directories
data_dir   = "rdf_analysis/rdf_specific"
output_dir = "rdf_figures"
os.makedirs(output_dir, exist_ok=True)

# Choose a single φ to plot
phi = 0.68

# Activity parameters to overlay
beta_values = [0.5, 1.0, 2.0]

# Marker mapping for β
marker_map = {
    0.5: 's',   # square
    1.0: 'o',   # circle
    2.0: '^'    # triangle
}

# Create one figure & axis
fig, ax = plt.subplots(figsize=(8, 6))

# Loop over each β and plot AA (solid red) & PP (dashed black)
for beta in beta_values:
    csv_path = os.path.join(data_dir, f"pdf_phi{phi}_beta{beta}.csv")
    if not os.path.exists(csv_path):
        print(f"⚠️ Missing {csv_path}; skipping β={beta}")
        continue

    # Read data from CSV
    r_vals, aa_vals, pp_vals = [], [], []
    with open(csv_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            r_vals.append(float(row['r']))
            aa_vals.append(float(row['rdf_aa']))
            pp_vals.append(float(row['rdf_pp']))

    marker = marker_map[beta]
    msize  = point_size**0.5

    # AA: dark red solid line + filled markers
    ax.plot(
        r_vals, aa_vals,
        label=fr"$AA,\ \beta={beta}$",
        color='darkred',
        lw=line_width, linestyle='-',
        marker=marker, markersize=msize
    )
    # PP: black dashed line + open markers
    ax.plot(
        r_vals, pp_vals,
        label=fr"$PP,\ \beta={beta}$",
        color='black',
        lw=line_width, linestyle='--',
        marker=marker, mfc='none', markersize=msize
    )

# Axis formatting
ax.set_xlim(0.5, 2.0)
ax.set_xlabel(r"$r$", fontsize=labelsize)
ax.set_ylabel(r"$g(r)$", fontsize=labelsize)
ax.tick_params(axis='both', which='major', labelsize=labelsize)
ax.grid(False)

# Add φ annotation inside the panel (upper right)
ax.text(
    0.15, 0.95,
    rf"$\phi = {phi}$",
    transform=ax.transAxes,
    ha='right', va='top',
    fontsize=fontsize
)

# Legend
ax.legend(
    title=r"$\mathrm{Contact},~\beta$",
    fontsize=labelsize * 0.9,
    title_fontsize=labelsize,
    loc='upper right',
    bbox_to_anchor=(0.99, 0.99)
)

# Save
plt.tight_layout()
outname = f"rdf_phi{phi}_AA_PP_single.png"
plt.savefig(os.path.join(output_dir, outname), dpi=300)
plt.show()
plt.close(fig)

print(f"✅ Saved φ={phi} plot to {outname}")
