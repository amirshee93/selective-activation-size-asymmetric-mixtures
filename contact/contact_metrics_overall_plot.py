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
csv_path = os.path.join(data_dir, "contact_metrics_overall.csv")

# Load Data
if not os.path.exists(csv_path):
    raise FileNotFoundError(f"❌ Error: The file {csv_path} does not exist. Please check the directory.")

df = pd.read_csv(csv_path)

# Convert values to numeric
def convert_value(value):
    try:
        return float(value)
    except:
        return np.nan

# Convert relevant columns
cols_to_convert = ["mean_contact_number", "variance", "over_coordinated_fraction",
                   "skewness", "excess_contact_probability", "phi", "beta"]
for col in cols_to_convert:
    df[col] = df[col].apply(convert_value)

# Remove invalid or zero values
df = df[(df["beta"] > 0) & (~df.isnull().any(axis=1))]

# Extract unique phi and beta values
phi_values = sorted(df["phi"].unique())
beta_values = sorted(df["beta"].unique())

# Create 2D grid for heatmap data (used for extent in imshow)
grid_phi, grid_beta = np.meshgrid(phi_values, beta_values)
extent = [min(phi_values), max(phi_values), min(beta_values), max(beta_values)]

# Function to generate heatmap data for a given metric
def generate_heatmap_data(value_column):
    heatmap_data = np.zeros_like(grid_phi, dtype=float)
    for i, phi in enumerate(phi_values):
        for j, beta in enumerate(beta_values):
            match = df[(df["phi"] == phi) & (df["beta"] == beta)]
            heatmap_data[j, i] = match[value_column].values[0] if not match.empty else np.nan
    return heatmap_data

# Generate heatmap data for each metric
heatmap_Z = generate_heatmap_data("mean_contact_number")
heatmap_variance = generate_heatmap_data("variance")
heatmap_over_coordinated_fraction = generate_heatmap_data("over_coordinated_fraction")
heatmap_skewness = generate_heatmap_data("skewness")
heatmap_excess_contact_prob = generate_heatmap_data("excess_contact_probability")

# Prepare lists for the five metrics
data_list = [heatmap_Z, heatmap_variance, heatmap_skewness, heatmap_over_coordinated_fraction, heatmap_excess_contact_prob]
titles = [r"$Z$", r"$\sigma^2$", r"$\gamma$", r"$P_{\ge 6}$", r"$P_{\ge 10}$"]
cmaps = ["coolwarm"] * 5

# Create a figure with 1 row and 5 columns of subplots
fig, axes = plt.subplots(1, 5, figsize=(16, 3), constrained_layout=True)
axes = axes.flatten()

# Plot each heatmap in its corresponding subplot
for i, ax in enumerate(axes):
    data = data_list[i]
    title = titles[i]
    cmap = cmaps[i]
    
    norm = mcolors.Normalize(vmin=np.nanmin(data), vmax=np.nanmax(data))
    im = ax.imshow(data, origin='lower', cmap=cmap, norm=norm, 
                   extent=extent, aspect='auto', interpolation='nearest')
    
    # Set y-axis to logarithmic scale
    ax.set_yscale("log")
    ax.set_yticks([0.5, 0.6, 1, 2])
    ax.set_yticklabels(["$0.5$", "", "$1$", "$2$"])
    
    # Add a panel label (a), (b), etc.
    panel_label = f"({chr(97 + i)})"
    ax.text(-0.25, 1.15, panel_label, transform=ax.transAxes,
            fontsize=19, fontweight='bold', va='top')
    
    # Set x-label only (all subplots are in the bottom row for a 1-row figure)
    ax.set_xlabel(r'$\phi$', fontsize=fontsize, labelpad=-5)
    # Set y-label only for the leftmost subplot
    if i == 0:
        ax.set_ylabel(r'$\beta$', fontsize=fontsize, labelpad=-5)
    else:
        ax.set_ylabel("")

    ax.set_xticks([0.65, 0.70])
    ax.set_xticklabels(["$0.65$", "$0.70$"])
    
    ax.tick_params(labelsize=labelsize)
    ax.tick_params(which='major', direction='in', bottom=True, top=True, left=True, right=True)
    ax.tick_params(which='minor', direction='in', bottom=True, top=True, left=True, right=True)
    
    # Add a colorbar for each subplot and set the label on top
    cbar = plt.colorbar(im, ax=ax)
    cbar.ax.tick_params(labelsize=labelsize)
    cbar.ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    cbar.ax.tick_params(which='major', direction='in', bottom=True, top=True, left=False, right=True)
    cbar.ax.tick_params(which='minor', direction='in', bottom=True, top=True, left=False, right=True)
    cbar.ax.xaxis.set_label_position('top')
    cbar.ax.set_xlabel(title, fontsize=fontsize, labelpad=10)

combined_filename = "contact_metrics_overall.png"
combined_path = os.path.join(output_dir, combined_filename)
plt.savefig(combined_path, dpi=600)
plt.close()
print(f"✅ Combined heatmaps saved to {combined_path}")
