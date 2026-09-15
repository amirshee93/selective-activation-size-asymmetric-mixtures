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
data_dir = "rdf_analysis"
output_dir = "rdf_figures"
os.makedirs(output_dir, exist_ok=True)
csv_path = os.path.join(data_dir, "rdf_metrics.csv")  # Updated CSV file

# Load Data
if not os.path.exists(csv_path):
    raise FileNotFoundError(f"❌ Error: The file {csv_path} does not exist. Run the analysis script first.")

df = pd.read_csv(csv_path)

# Convert values to numeric
def convert_value(value):
    try:
        return float(value)
    except:
        return np.nan  # Return NaN for invalid values

# Convert relevant columns
columns_to_convert = [
    "CN_total", "CN_active-active", "CN_passive-passive", "CN_active-passive", "CN_passive-active",
    "Q6_active", "Q6_passive", "size_ratio", "phi", "shear_rate"
]
for col in columns_to_convert:
    df[col] = df[col].apply(convert_value)

# Calculate Q6_total as the average of active and passive Q6 (if not already provided)
df["Q6_total"] = (df["Q6_active"] + df["Q6_passive"]) / 2

# Filter for shear rate = 10^{-5}
df = df[np.isclose(df["shear_rate"], 10**-5, atol=1e-7)]
if df.empty:
    raise ValueError("⚠️ No data found for shear rate 10^{-5}. Check if the analysis ran correctly.")

# Extract unique phi and size_ratio values
phi_values = sorted(df["phi"].unique())
size_ratio_values = sorted(df["size_ratio"].unique())

# Create 2D grid (used for extent in imshow)
grid_phi, grid_size_ratio = np.meshgrid(phi_values, size_ratio_values)
extent = [min(phi_values), max(phi_values), min(size_ratio_values), max(size_ratio_values)]

# Function to generate heatmap data from a specified column
def generate_heatmap_data(value_column):
    heatmap_data = np.zeros_like(grid_phi, dtype=float)
    for i, phi in enumerate(phi_values):
        for j, size_ratio in enumerate(size_ratio_values):
            match = df[(df["phi"] == phi) & (df["size_ratio"] == size_ratio)]
            heatmap_data[j, i] = match[value_column].values[0] if not match.empty else np.nan
    return heatmap_data

# Generate heatmap data for each metric
heatmap_cn_total  = generate_heatmap_data("CN_total")
heatmap_cn_aa     = generate_heatmap_data("CN_active-active")
heatmap_cn_pp     = generate_heatmap_data("CN_passive-passive")
heatmap_cn_ap     = generate_heatmap_data("CN_active-passive")
heatmap_cn_pa     = generate_heatmap_data("CN_passive-active")
heatmap_q6_active = generate_heatmap_data("Q6_active")
heatmap_q6_passive= generate_heatmap_data("Q6_passive")
heatmap_q6_total  = generate_heatmap_data("Q6_total")

# Prepare lists for the eight metrics
data_list = [heatmap_cn_total, heatmap_cn_aa, heatmap_cn_pp, heatmap_cn_ap,
             heatmap_cn_pa, heatmap_q6_active, heatmap_q6_passive, heatmap_q6_total]
titles = [r"$CN_{\rm Overall}$", r"$CN_{\rm AA}$", r"$CN_{\rm PP}$",
          r"$CN_{\rm AP}$", r"$CN_{\rm PA}$",
          r"$Q_{6}^{\rm A}$", r"$Q_{6}^{\rm P}$", r"$Q_{6}^{\rm Overall}$"]
cmaps = ["inferno", "inferno", "inferno", "inferno", "inferno", "coolwarm", "coolwarm", "coolwarm"]

# Create a figure with 2 rows and 4 columns of subplots
fig, axes = plt.subplots(2, 4, figsize=(16, 6), constrained_layout=True)
axes = axes.flatten()  # Flatten the 2D array for easier iteration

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
    
    # Set subplot title
    #ax.set_title(title, fontsize=fontsize)
    ax.tick_params(labelsize=labelsize)
    ax.tick_params(which='major', direction='in', bottom=True, top=True, left=True, right=True)
    ax.tick_params(which='minor', direction='in', bottom=True, top=True, left=True, right=True)


    ax.set_xticks([0.65, 0.70])
    ax.set_xticklabels(["$0.65$", "$0.70$"])

    ax.xaxis.set_minor_locator(AutoMinorLocator(5))

    panel_label = f"({chr(97 + i)})"  # chr(97) is 'a'
    ax.text(-0.20, 0.95, panel_label, transform=ax.transAxes,
            fontsize=19, fontweight='bold', va='top')
    
    # Set x-label only for the bottom row and y-label only for the leftmost column
    if i >= 4:
        ax.set_xlabel(r'$\phi$', fontsize=fontsize, labelpad=-5)
    if i % 4 == 0:
        ax.set_ylabel(r'$\beta$', fontsize=fontsize, labelpad = -5)
    
    # Add a colorbar for each subplot
    cbar = plt.colorbar(im, ax=ax)
    cbar.ax.tick_params(labelsize=labelsize)
    cbar.ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    cbar.ax.tick_params(which='major', direction='in', bottom=True, top=True, left=False, right=True)
    cbar.ax.tick_params(which='minor', direction='in', bottom=True, top=True, left=False, right=True)
    cbar.ax.set_ylabel(title, fontsize=fontsize)

#plt.suptitle("Heatmaps of CN and Q6 Metrics", fontsize=16)
combined_filename = "CN_Q6.png"
combined_path = os.path.join(output_dir, combined_filename)
plt.savefig(combined_path, dpi=600)
plt.close()
print(f"✅ Combined heatmaps saved to {combined_path}")
