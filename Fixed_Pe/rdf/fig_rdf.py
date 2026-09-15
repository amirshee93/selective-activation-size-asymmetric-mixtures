import os
import csv
import numpy as np
import matplotlib.pyplot as plt

# Define input and output directories
data_dir = "rdf_analysis/rdf_specific"     # Directory where RDF CSV files are stored
output_dir = "rdf_figures/rdf_specific"    # Directory to save RDF plots
os.makedirs(output_dir, exist_ok=True)

# Specific φ and β values to plot
phi_values = [0.68, 0.69, 0.70]
beta_values = [0.5, 1.0, 2.0]

marker_size = 6

# Loop over each combination of φ and β
for phi in phi_values:
    for beta in beta_values:
        csv_filename = f"pdf_phi{phi}_beta{beta:.2f}.csv"
        csv_path = os.path.join(data_dir, csv_filename)
        
        if not os.path.exists(csv_path):
            print(f"⚠️ File {csv_path} not found. Skipping φ={phi}, β={beta}...")
            continue

        # --- Read CSV with csv module into NumPy arrays ---
        with open(csv_path, newline='') as f:
            reader = csv.reader(f)
            header = next(reader)
            # Map column names to indices
            idx = {name: i for i, name in enumerate(header)}
            
            # Prepare lists
            r_list = []
            total_list = []
            aa_list = []
            pp_list = []
            ap_list = []
  
            
            for row in reader:
                # Skip empty rows
                if not row: 
                    continue
                r_list.append(float(row[idx['r']]))
                total_list.append(float(row[idx['rdf_total']]))
                aa_list.append(float(row[idx['rdf_aa']]))
                pp_list.append(float(row[idx['rdf_pp']]))
                ap_list.append(float(row[idx['rdf_ap']]))

        
        # Convert to NumPy arrays
        r         = np.array(r_list)
        rdf_total = np.array(total_list)
        rdf_aa    = np.array(aa_list)
        rdf_pp    = np.array(pp_list)
        rdf_ap    = np.array(ap_list)
        # ----------------------------------------------------

        # Create a new plot for this φ and β combination
        plt.figure(figsize=(8, 6))
        plt.plot(r, rdf_total, label='Total', lw=2, marker='o', markersize=marker_size)
        plt.plot(r, rdf_aa,    label='Active-Active (AA)', lw=2, marker='s', markersize=marker_size)
        plt.plot(r, rdf_pp,    label='Passive-Passive (PP)', lw=2, marker='d', markersize=marker_size)
        plt.plot(r, rdf_ap,    label='Active-Passive (AP)', lw=2, marker='^', markersize=marker_size)
        
        plt.xlabel("r", fontsize=12)
        plt.ylabel("g(r)", fontsize=12)
        plt.xlim(0, 2.0)
        plt.title(f"RDF Curves for φ = {phi}, β = {beta}", fontsize=14)
        plt.legend()
        plt.grid(True)
        
        # Save the plot as a PNG file
        plot_filename = f"rdf_phi{phi}_beta{beta}.png"
        plot_path = os.path.join(output_dir, plot_filename)
        plt.savefig(plot_path, dpi=300)
        plt.show()
        plt.close()
        print(f"✅ Saved RDF plot for φ = {phi}, β = {beta} to {plot_path}")
