import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.ticker import AutoMinorLocator 

# -----------------------------
# Set Parameters
# -----------------------------
plt.rcParams['text.usetex'] = True
plt.rcParams['font.family'] = 'Helvetica'
fontsize = 22
labelsize = 18

# -----------------------------
# Choose which shear to plot
# -----------------------------
TARGET_SHEAR = -6.0  # ← change this to the desired shear value present in your CSV

# -----------------------------
# Define input file and output directory
# -----------------------------
data_dir = "."
output_dir = "."
os.makedirs(output_dir, exist_ok=True)
csv_path = os.path.join(data_dir, "contact_metrics_overall.csv")

# -----------------------------
# Load Data
# -----------------------------
if not os.path.exists(csv_path):
    raise FileNotFoundError(f"❌ Error: The file {csv_path} does not exist. Please check the directory.")

df = pd.read_csv(csv_path)

# -----------------------------
# Convert values to numeric
# -----------------------------
def convert_value(value):
    try:
        return float(value)
    except:
        return np.nan

cols_to_convert = [
    "shear",
    "phi",
    "size_ratio",
    "mean_contact_number",
    "variance",
    "over_coordinated_fraction",
    "skewness",
    "excess_contact_probability"
]
for col in cols_to_convert:
    df[col] = df[col].apply(convert_value)

# -----------------------------
# Filter for the chosen shear
# -----------------------------
df = df[df["shear"] == TARGET_SHEAR]
if df.empty:
    all_shears = sorted(pd.read_csv(csv_path)["shear"].dropna().unique())
    raise ValueError(f"‼️ No rows found with shear = {TARGET_SHEAR}. Available shears: {all_shears}")

# -----------------------------
# Remove invalid or zero size_ratio values and any NaNs
# -----------------------------
df = df[(df["size_ratio"] > 0) & (~df.isnull().any(axis=1))]

# -----------------------------
# Ensemble averaging: group by phi and size_ratio, then take the mean of each metric
# -----------------------------
metrics = [
    "mean_contact_number",
    "variance",
    "over_coordinated_fraction",
    "skewness",
    "excess_contact_probability"
]
df_avg = (
    df
    .groupby(["phi", "size_ratio"], as_index=False)[metrics]
    .mean()
)

# -----------------------------
# Extract unique phi and size_ratio values from the averaged DataFrame
# -----------------------------
phi_values = np.array(sorted(df_avg["phi"].unique()))
size_ratio_values = np.array(sorted(df_avg["size_ratio"].unique()))

# -----------------------------
# Compute cell edges for the φ axis (linear spacing)
# -----------------------------
if len(phi_values) > 1:
    φ_spacing = np.diff(phi_values).mean()
else:
    φ_spacing = 0.01
phi_edges = np.concatenate(([phi_values[0] - φ_spacing/2], phi_values + φ_spacing/2))

# -----------------------------
# Compute cell edges for the size_ratio axis in log-space
# -----------------------------
log_sr = np.log10(size_ratio_values)
if len(log_sr) > 1:
    log_spacing = np.diff(log_sr).mean()
else:
    log_spacing = 0.01
log_sr_edges = np.concatenate(([log_sr[0] - log_spacing/2], log_sr + log_spacing/2))
size_ratio_edges = 10 ** log_sr_edges

# -----------------------------
# Build meshgrid for pcolormesh
# -----------------------------
X, Y = np.meshgrid(phi_edges, size_ratio_edges)

# -----------------------------
# Function to generate heatmap data array (shape: [len(size_edges)-1, len(phi_edges)-1])
# -----------------------------
def generate_pcolormesh_array(value_column):
    """
    Returns a 2D array of shape (n_sr, n_phi) where n_phi = len(phi_edges)-1
    and n_sr = len(size_ratio_edges)-1. Each cell is filled with the averaged
    metric at (phi, size_ratio); missing combos become np.nan.
    """
    n_phi = len(phi_edges) - 1
    n_sr  = len(size_ratio_edges) - 1
    arr = np.full((n_sr, n_phi), np.nan, dtype=float)
    for i, φ in enumerate(phi_values):
        for j, β in enumerate(size_ratio_values):
            subset = df_avg[(df_avg["phi"] == φ) & (df_avg["size_ratio"] == β)]
            if not subset.empty:
                arr[j, i] = subset[value_column].values[0]
    return arr

# -----------------------------
# Generate 2D arrays for each metric
# -----------------------------
heatmap_Z                     = generate_pcolormesh_array("mean_contact_number")
heatmap_variance              = generate_pcolormesh_array("variance")
heatmap_over_coordinated_frac = generate_pcolormesh_array("over_coordinated_fraction")
heatmap_skewness              = generate_pcolormesh_array("skewness")
heatmap_excess_contact_prob   = generate_pcolormesh_array("excess_contact_probability")

# -----------------------------
# Prepare lists for the five metrics
# -----------------------------
data_list = [
    heatmap_Z,
    heatmap_variance,
    heatmap_skewness,
    heatmap_over_coordinated_frac,
    heatmap_excess_contact_prob
]
titles = [
    r"$Z$",
    r"$\sigma^2$",
    r"$\gamma$",
    r"$P_{\ge 6}$",
    r"$P_{\ge 10}$"
]
cmaps = ["coolwarm"] * 5  # same colormap for all

# -----------------------------
# Create a figure with 1 row and 5 columns of subplots
# -----------------------------
fig, axes = plt.subplots(1, 5, figsize=(18, 6), constrained_layout=True)
axes = axes.flatten()

# -----------------------------
# Plot each heatmap in its corresponding subplot using pcolormesh
# -----------------------------
for idx, ax in enumerate(axes):
    data = data_list[idx]
    title = titles[idx]
    cmap  = cmaps[idx]
    
    # Use a linear Normalize (you can switch to LogNorm if needed)
    vmin = np.nanmin(data)
    vmax = np.nanmax(data)
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    
    # Plot with pcolormesh
    mesh = ax.pcolormesh(
        X, Y,                    # edge coordinates
        data,                    # cell values (shape: (n_sr, n_phi))
        cmap=cmap,
        norm=norm,
        shading="auto"
    )
    
    # Set y-axis to log scale
    ax.set_yscale("log")
    
    # Manually set y-ticks every 0.1 from 0.5 to 2.0
    yticks = np.round(np.arange(0.5, 2.01, 0.1), 1)
    yticklabels = [f"${tick:.1f}$" for tick in yticks]
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels)
    
    # Panel label (a), (b), etc.
    panel_label = f"({chr(97 + idx)})"
    ax.text(-0.25, 1.15, panel_label, transform=ax.transAxes,
            fontsize=19, fontweight='bold', va='top')
    
    # X‐axis labels
    ax.set_xlabel(r'$\phi$', fontsize=fontsize, labelpad=0)
    if idx == 0:
        ax.set_ylabel(r'$\beta = R_p/R_a$', fontsize=fontsize, labelpad=0)
    else:
        ax.set_ylabel("")
    
    # Set x‐ticks to two representative φ values (adjust as needed)
    ax.set_xticks([0.65, 0.70])
    ax.set_xticklabels([r"$0.65$", r"$0.70$"])
    
    ax.tick_params(labelsize=labelsize, direction='in', which='both', top=True, right=True)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    
    # Add colorbar above each subplot, with title = metric
    cbar = plt.colorbar(mesh, ax=ax, orientation="vertical", pad=0.02)
    cbar.ax.tick_params(labelsize=labelsize, direction='in')
    cbar.ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    cbar.ax.tick_params(which='minor', direction='in')
    cbar.ax.xaxis.set_label_position('top')
    cbar.ax.set_xlabel(title, fontsize=fontsize, labelpad=8)

# -----------------------------
# Save the combined figure as “contact_metrics_overall.png”
# -----------------------------
combined_filename = "contact_metrics_overall.png"
combined_path = os.path.join(output_dir, combined_filename)
plt.savefig(combined_path, dpi=600)
plt.show()
plt.close()

print(f"✅ Combined heatmaps (with custom β‐grid) saved to {combined_path}")
