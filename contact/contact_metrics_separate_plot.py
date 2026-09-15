import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.ticker import AutoMinorLocator 

# Set Parameters
plt.rcParams['text.usetex'] = True
plt.rcParams['font.family'] = 'Helvetica'
fontsize = 22
labelsize = 18

# Define input file and output directory
data_dir = "contact_distribution"
output_dir = "figures"
os.makedirs(output_dir, exist_ok=True)
csv_path = os.path.join(data_dir, "contact_metrics_seperate.csv")

# Load Data
if not os.path.exists(csv_path):
    raise FileNotFoundError(f"❌ Error: The file {csv_path} does not exist. Please check the directory.")

df = pd.read_csv(csv_path)

# Extract unique phi and size_ratio values
phi_values = sorted(df["phi"].unique())
size_ratio_values = sorted(df["size_ratio"].unique())

# Ensure size_ratio is strictly positive for log scaling
size_ratio_values = [sr for sr in size_ratio_values if sr > 0]

# Create 2D grid (used for extent in imshow)
grid_phi, grid_size_ratio = np.meshgrid(phi_values, size_ratio_values)
extent = [min(phi_values), max(phi_values), min(size_ratio_values), max(size_ratio_values)]

def generate_heatmap_data(value_column):
    heatmap_data = np.full(grid_phi.shape, np.nan, dtype=float)
    for i, phi in enumerate(phi_values):
        for j, size_ratio in enumerate(size_ratio_values):
            match = df[(df["phi"] == phi) & (df["size_ratio"] == size_ratio)]
            if not match.empty:
                heatmap_data[j, i] = match[value_column].values[0]
    # Replace NaN values with the minimum available value (or a small positive number)
    nan_mask = np.isnan(heatmap_data)
    if np.any(nan_mask):
        min_value = np.nanmin(heatmap_data)
        heatmap_data[nan_mask] = min_value if min_value > 0 else 1e-5
    return heatmap_data

# Define metrics as a list of tuples: (column, title, filename)
metrics = [
    ("Z_active", r"$Z_A$", "Z_active_heatmap.png"),
    ("variance_active", r"$\sigma_A$", "variance_active_heatmap.png"),
    ("skewness_active", r"$\gamma_{A}$", "skewness_active_heatmap.png"),
    ("over_coordinated_fraction_active", r"$P^{A}_{\geq 6}$", "over_coordinated_fraction_active_heatmap.png"),
    ("excess_contact_probability_active", r"$P^{A}_{\geq 10}$", "excess_contact_probability_active_heatmap.png"),
    
    ("Z_passive", r"$Z_P$", "Z_passive_heatmap.png"),
    ("variance_passive", r"$\sigma_P$", "variance_passive_heatmap.png"),
    ("skewness_passive", r"$\gamma_{P}$", "skewness_passive_heatmap.png"),
    ("over_coordinated_fraction_passive", r"$P^{P}_{\geq 6}$", "over_coordinated_fraction_passive_heatmap.png"),
    ("excess_contact_probability_passive", r"$P^{P}_{\geq 10}$", "excess_contact_probability_passive_heatmap.png"),
    
    ("Z_active_passive", r"$Z_{AP}$", "Z_active_passive_heatmap.png"),
    ("variance_active_passive", r"$\sigma_{AP}$", "variance_active_passive_heatmap.png"),
    ("skewness_active_passive", r"$\gamma_{AP}$", "skewness_active_passive_heatmap.png"),
    ("over_coordinated_fraction_active_passive", r"$P^{AP}_{\geq 6}$", "over_coordinated_fraction_active_passive_heatmap.png"),
    ("excess_contact_probability_active_passive", r"$P^{AP}_{\geq 10}$", "excess_contact_probability_active_passive_heatmap.png")
]

# Create a single figure with 3 rows and 5 columns of subplots
fig, axes = plt.subplots(nrows=3, ncols=5, figsize=(16, 9), constrained_layout=True)
axes = axes.flatten()

# Plot each heatmap in its corresponding subplot
for i, (column, title, filename) in enumerate(metrics):
    data = generate_heatmap_data(column)
    ax = axes[i]
    cmap = plt.get_cmap("coolwarm")
    
    # Use linear normalization for the color scale
    norm = mcolors.Normalize(vmin=np.nanmin(data), vmax=np.nanmax(data))
    im = ax.imshow(data, origin='lower', cmap=cmap, norm=norm,
                   extent=extent, aspect='auto', interpolation='nearest')
    
    # Set y-axis to logarithmic scale
    ax.set_yscale("log")
    ax.set_yticks([0.5, 0.6, 1, 2])
    ax.set_yticklabels(["$0.5$", "", "$1$", "$2$"])

    
    # Add a panel label (e.g., (a), (b), etc.)
    panel_label = f"({chr(97 + i)})"
    ax.text(-0.25, 1.15, panel_label, transform=ax.transAxes,
            fontsize=19, fontweight='bold', va='top')
    
    # Set x-label only for the bottom row subplots
    if i // 5 == 2:
        ax.set_xlabel(r'$\phi$', fontsize=fontsize, labelpad=-5)
    else:
        ax.set_xlabel("")
    
    # Set y-label only for the leftmost column subplots
    if i % 5 == 0:
        ax.set_ylabel(r'$\beta$', fontsize=fontsize, labelpad=-10)
    else:
        ax.set_ylabel("")

    ax.set_xticks([0.65, 0.70])
    ax.set_xticklabels(["$0.65$", "$0.70$"])
    
    ax.tick_params(labelsize=labelsize)
    ax.tick_params(which='major', direction='in', bottom=True, top=True, left=True, right=True)
    ax.tick_params(which='minor', direction='in', bottom=True, top=True, left=True, right=True)
    ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    
    # Add a colorbar to each subplot with the label on top
    cbar = plt.colorbar(im, ax=ax)
    cbar.ax.tick_params(labelsize=labelsize)
    cbar.ax.xaxis.set_label_position('top')
    cbar.ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    cbar.ax.tick_params(which='major', direction='in', bottom=True, top=True, left=False, right=True)
    cbar.ax.tick_params(which='minor', direction='in', bottom=True, top=True, left=False, right=True)
    cbar.ax.set_xlabel(title, fontsize=fontsize, labelpad=10)

# Save the combined figure
combined_filename = "contact_metrics_seperate.png"
combined_path = os.path.join(output_dir, combined_filename)
plt.savefig(combined_path, dpi=600)
plt.close()
print(f"✅ Combined heatmaps saved to {combined_path}")
