import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import AutoMinorLocator 

# Set Parameters
plt.rcParams['text.usetex'] = True
plt.rcParams['font.family'] = 'Helvetica'
fontsize = 18
labelsize = 15

# Read CSV data (update the filename if necessary)
df = pd.read_csv("data.csv")

# Pivot the data so that 'phi' are the columns and 'size_ratio' are the rows.
pivot = df.pivot(index="size_ratio", columns="phi", values="yield_stress")
pivot = pivot.sort_index().sort_index(axis=1)

# Get the unique phi and size_ratio values.
phi = pivot.columns.to_numpy()         # phi values (x-axis, assumed linear)
size_ratio = pivot.index.to_numpy()      # size_ratio values (y-axis, assumed log-spaced)

# Compute cell edges for the phi axis (linear spacing)
if len(phi) > 1:
    phi_spacing = np.diff(phi).mean()
else:
    phi_spacing = 0.01
phi_edges = np.concatenate(([phi[0] - phi_spacing/2], phi + phi_spacing/2))

# Compute cell edges for the size_ratio axis in log-space.
log_sr = np.log10(size_ratio)
if len(log_sr) > 1:
    log_spacing = np.diff(log_sr).mean()
else:
    log_spacing = 0.01
log_sr_edges = np.concatenate(([log_sr[0] - log_spacing/2], log_sr + log_spacing/2))
# Convert the log10 edges back to the original (linear) scale.
size_ratio_edges_linear = 10 ** log_sr_edges

# Create a meshgrid for pcolormesh using linear scale for y-axis.
X, Y = np.meshgrid(phi_edges, size_ratio_edges_linear)

def plot_native_logscale_custom_ticks():
    fig, ax = plt.subplots(figsize=(8, 6))
    cmap = plt.get_cmap("coolwarm")
    
    # Automatically set the colorbar range based on the data
    # Make sure to filter out any non-positive values if needed, since LogNorm requires positive numbers.
    positive_values = pivot.values[pivot.values > 0]
    cb_min = 1e-5 # Alternatively, you might choose a specific minimum if needed.
    cb_max = positive_values.max()
    norm = LogNorm(vmin=cb_min, vmax=cb_max)

    
    # Plot the heat map using pcolormesh on the original scale.
    c = ax.pcolormesh(X, Y, pivot.values, cmap=cmap, norm=norm, shading="auto")

    # Set the y-axis to log scale.
    ax.set_yscale("log")
    
    # Manually set y-ticks at 0.5, 1, and 2 and label them as $0.5$, $1.0$, and $2.0$.
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0])
    ax.set_yticklabels([r"$0.5$", r"$0.6$", r"$0.7$", r"$0.8$", r"$0.9$", r"$1.0$", r"$1.1$", r"$1.2$", r"$1.3$", r"$1.4$", r"$1.5$", r"$1.6$", r"$1.7$", r"$1.8$", r"$1.9$", r"$2.0$"])
    
    ax.set_xlabel(r"$\phi$", fontsize=fontsize)
    ax.set_ylabel(r"$\beta = R_p/R_a$", fontsize=fontsize)
    ax.tick_params(labelsize=labelsize, direction='in', which='both', top = True, right = True)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))

    ax.text(0.62, 1.0, r'$\mathbf{Unjamming}$', fontsize=fontsize, fontweight='normal', va='top')
    ax.text(0.68, 1.0, r'$\mathbf{Jamming}$', fontsize=fontsize, fontweight='normal', va='top')

    
    # Add a colorbar and label it
    cbar = plt.colorbar(c, ax=ax)
    cbar.set_label(r"$\sigma_Y$", fontsize=fontsize)
    cbar.ax.tick_params(direction='in', which='both', labelsize=labelsize)
    
    plt.tight_layout()
    plt.savefig("yield_stress_heatmap.png", format="png", dpi=600)
    plt.show()
    plt.close()

if __name__ == "__main__":
    plot_native_logscale_custom_ticks()
