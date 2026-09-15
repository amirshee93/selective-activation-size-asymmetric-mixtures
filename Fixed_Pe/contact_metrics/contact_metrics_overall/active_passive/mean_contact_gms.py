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
# List of shear rates to plot
# -----------------------------
TARGET_SHEARS = [-6.0, -5.0, -4.0, -3.0, -2.0]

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
# Filter for the chosen shears
# -----------------------------
df = df[df["shear"].isin(TARGET_SHEARS)]
if df.empty:
    all_shears = sorted(pd.read_csv(csv_path)["shear"].dropna().unique())
    raise ValueError(f"‼️ No rows found with shears in {TARGET_SHEARS}. Available shears: {all_shears}")

# -----------------------------
# Remove invalid or zero size_ratio values and any NaNs
# -----------------------------
df = df[(df["size_ratio"] > 0) & (~df.isnull().any(axis=1))]

# -----------------------------
# Ensemble averaging: group by shear, phi, and size_ratio, then take the mean of each metric
# -----------------------------
metrics = ["mean_contact_number"]
df_avg_all = (
    df
    .groupby(["shear", "phi", "size_ratio"], as_index=False)[metrics]
    .mean()
)

# -----------------------------
# Determine unique phi and size_ratio values across all TARGET_SHEARS
# -----------------------------
phi_values = np.array(sorted(df_avg_all["phi"].unique()))
size_ratio_values = np.array(sorted(df_avg_all["size_ratio"].unique()))

# -----------------------------
# Compute cell edges for the φ axis (linear spacing)
# -----------------------------
if len(phi_values) > 1:
    phi_spacing = np.diff(phi_values).mean()
else:
    phi_spacing = 0.01
phi_edges = np.concatenate(([phi_values[0] - phi_spacing/2], phi_values + phi_spacing/2))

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
# Function to generate heatmap data array for a given shear
# -----------------------------
def generate_pcolormesh_array(df_avg_shear, value_column):
    """
    Returns a 2D array of shape (n_sr, n_phi) where n_phi = len(phi_edges)-1
    and n_sr = len(size_ratio_edges)-1. Each cell is filled with the averaged
    metric at (phi, size_ratio) for the specified shear; missing combos become np.nan.
    """
    n_phi = len(phi_edges) - 1
    n_sr  = len(size_ratio_edges) - 1
    arr = np.full((n_sr, n_phi), np.nan, dtype=float)
    for i, φ in enumerate(phi_values):
        for j, β in enumerate(size_ratio_values):
            subset = df_avg_shear[
                (df_avg_shear["phi"] == φ) &
                (df_avg_shear["size_ratio"] == β)
            ]
            if not subset.empty:
                arr[j, i] = subset[value_column].values[0]
    return arr

# -----------------------------
# Generate 2D arrays (mean_contact_number) for each shear
# -----------------------------
heatmap_list = []
for shear in TARGET_SHEARS:
    df_avg_shear = df_avg_all[df_avg_all["shear"] == shear]
    heatmap = generate_pcolormesh_array(df_avg_shear, "mean_contact_number")
    heatmap_list.append(heatmap)

# -----------------------------
# Determine global vmin and vmax among all heatmaps (for consistent color scaling)
# -----------------------------
all_data = np.concatenate([arr.flatten() for arr in heatmap_list])
vmin = np.nanmin(all_data)
vmax = np.nanmax(all_data)
norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

# -----------------------------
# Create a figure with 1 row and len(TARGET_SHEARS) columns of subplots
# -----------------------------
n_shears = len(TARGET_SHEARS)
fig, axes = plt.subplots(1, n_shears, figsize=(4 * n_shears, 6), constrained_layout=True)

for idx, (ax, shear, data) in enumerate(zip(axes, TARGET_SHEARS, heatmap_list)):
    # Plot heatmap for mean_contact_number
    mesh = ax.pcolormesh(
        X, Y,
        data,
        cmap="coolwarm",
        norm=norm,
        shading="auto"
    )

    # Set y-axis to log scale
    ax.set_yscale("log")

    # Manually set y-ticks every 0.1 from min to max size_ratio
    yticks = np.round(np.arange(size_ratio_values.min(), size_ratio_values.max() + 0.1, 0.1), 1)
    # Only keep those yticks that are within the size_ratio range
    yticks = yticks[(yticks >= size_ratio_values.min()) & (yticks <= size_ratio_values.max())]
    yticklabels = [f"{tick:.1f}" for tick in yticks]
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels)

    # Panel label with shear value
    panel_label = f"( {idx + 1} )  $\dot\gamma$ = {shear:.0f}"
    ax.text(0.5, 1.08, panel_label, transform=ax.transAxes,
            fontsize=18, fontweight='bold', ha='center')

    # X‐axis labels
    ax.set_xlabel(r'$\phi$', fontsize=fontsize, labelpad=4)
    if idx == 0:
        ax.set_ylabel(r'$\beta = R_p/R_a$', fontsize=fontsize, labelpad=4)
    else:
        ax.set_ylabel("")

    # Set x‐ticks to two representative φ values (adjust if needed)
    # Here we pick the two middle φ values, or fall back to the first two
    if len(phi_values) >= 2:
        mid = len(phi_values) // 2
        xticks = [phi_values[mid - 1], phi_values[mid]]
    else:
        xticks = phi_values[:2]
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"{x:.2f}" for x in xticks])

    ax.tick_params(labelsize=labelsize, direction='in', which='both', top=True, right=True)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))

    # Add colorbar for each subplot
    cbar = plt.colorbar(mesh, ax=ax, orientation="vertical", pad=0.02)
    cbar.ax.tick_params(labelsize=labelsize, direction='in')
    cbar.ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    cbar.ax.tick_params(which='minor', direction='in')
    cbar.ax.xaxis.set_label_position('top')
    cbar.ax.set_xlabel(r"$\langle Z \rangle$", fontsize=fontsize, labelpad=8)

# -----------------------------
# Save the figure
# -----------------------------
output_filename = "mean_contact_number_heatmaps_shears.png"
output_path = os.path.join(output_dir, output_filename)
plt.savefig(output_path, dpi=600)
plt.show()
plt.close()

print(f"✅ Mean contact number heatmaps for shears {TARGET_SHEARS} saved to {output_path}")
