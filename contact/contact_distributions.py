import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator 

# Set Parameters
plt.rcParams['text.usetex'] = True
plt.rcParams['font.family'] = 'Helvetica'
fontsize = 22
labelsize = 18

# Define input and output directories
data_dir = "rdf_analysis/rdf_specific"     # Directory where RDF CSV files are stored
output_dir = "rdf_figures/rdf_specific"      # Directory to save RDF plots
os.makedirs(output_dir, exist_ok=True)

# Set phi to 0.7 and define beta values
phi = 0.70
beta_values = [0.5, 1.0, 2.0]

marker_size = 6

# Define different markers for each RDF curve
markers = {
    "rdf_total": "o",   # circle
    "rdf_aa": "s",      # square
    "rdf_pp": "d",      # diamond
    "rdf_ap": "^",      # triangle up
    "rdf_pa": ">"       # triangle right
}

# Define different colors for each RDF curve
colors = {
    "rdf_total": "black",
    "rdf_aa": "maroon",
    "rdf_pp": "lightblue",
    "rdf_ap": "olive",
    "rdf_pa": "lightgreen"
}

# Create a figure with 1 row and 3 columns of subplots
fig, axes = plt.subplots(1, 3, figsize=(16, 4), sharey=True)

left_margin = 0.06
right_margin = 0.98
bottom_margin = 0.12
top_margin = 0.90
wspace = 0.10
hspace = 0.0
fig.subplots_adjust(left=left_margin, right=right_margin, bottom=bottom_margin, top=top_margin, wspace=wspace, hspace=hspace)

# Loop over each beta value and corresponding subplot axis
for i, (ax, beta) in enumerate(zip(axes, beta_values)):
    # Construct the CSV file name for the given phi and beta
    csv_filename = f"pdf_phi{phi}_beta{beta}.csv"
    csv_path = os.path.join(data_dir, csv_filename)
    
    if not os.path.exists(csv_path):
        print(f"File {csv_path} not found. Skipping $\\phi={phi}$, $\\beta={beta}$...")
        continue
    
    # Load the RDF data from CSV
    df = pd.read_csv(csv_path)
    
    # Plot the RDF curves with different markers and colors
    ax.plot(df['r'], df['rdf_total'], label=r'$g$', lw=2,
            marker=markers["rdf_total"], markersize=marker_size, color=colors["rdf_total"])
    ax.plot(df['r'], df['rdf_aa'], label=r'$g_{AA}$', lw=2,
            marker=markers["rdf_aa"], markersize=marker_size, color=colors["rdf_aa"])
    ax.plot(df['r'], df['rdf_pp'], label=r'$g_{PP}$', lw=2,
            marker=markers["rdf_pp"], markersize=marker_size, color=colors["rdf_pp"])
    ax.plot(df['r'], df['rdf_ap'], label=r'$g_{AP}$', lw=2,
            marker=markers["rdf_ap"], markersize=marker_size, color=colors["rdf_ap"])
    ax.plot(df['r'], df['rdf_pa'], label=r'$g_{PA}$', lw=2,
            marker=markers["rdf_pa"], markersize=marker_size, color=colors["rdf_pa"])
    
    # Set subplot labels and title
    ax.set_xlabel('$r$', fontsize=fontsize, labelpad=-2)
    ax.set_xlim(0, 2.0)
    ax.tick_params(direction='in', which='both', labelsize=labelsize)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.set_title(fr'$\phi = {phi},~\beta = {beta}$', fontsize=fontsize)
    ax.grid(False)
    ax.tick_params(which='major', direction='in', bottom=True, top=True, left=True, right=True)
    ax.tick_params(which='minor', direction='in', bottom=True, top=True, left=True, right=True)
    
    # Remove the legend frame by setting frameon=False
    ax.legend(loc='upper left', ncol=2, fontsize=fontsize-5,
              markerfirst=False, labelspacing=0.5, handletextpad=0.3, frameon=False)
    
    # Add panel label (a), (b), (c) in the upper left corner
    panel_label = f"({chr(97 + i)})"  # chr(97) is 'a'
    ax.text(0.90, 0.95, panel_label, transform=ax.transAxes,
            fontsize=19, fontweight='bold', va='top')

# Only the leftmost subplot gets the y-label
axes[0].set_ylabel('$g(r)$', fontsize=fontsize)

plot_filename = f"rdf_phi{phi}.pdf"
plot_path = os.path.join(output_dir, plot_filename)
plt.savefig(plot_path, dpi=600)
plt.close()
print(f"✅ Saved combined RDF plot")
