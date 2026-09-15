#!/usr/bin/env python3
import os, glob, re, csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from scipy.optimize import curve_fit
import matplotlib.cm as cm
from matplotlib.lines import Line2D
import matplotlib.gridspec as gridspec

# ---------------------------
# Plot settings
# ---------------------------
plt.rcParams['text.usetex']    = True
plt.rcParams['font.family']    = 'Helvetica'
plt.rcParams['xtick.direction']= 'in'
plt.rcParams['ytick.direction']= 'in'
fontsize = 20
labelsize= 16

# ---------------------------
# Herschel–Bulkley model & fit
# ---------------------------
def herschel_bulkley_model(sr, sigma_Y, k, n):
    return sigma_Y + k*sr**n

def compute_yield_stress(sr, st, max_rel_error=0.25):
    try:
        popt, pcov = curve_fit(
            herschel_bulkley_model,
            sr, st,
            p0=[1e-4,1.0,0.5],
            bounds=([0,0,0],[np.inf,np.inf,1])
        )
        sigma_Y     = popt[0]
        sigma_Y_err = np.sqrt(np.diag(pcov))[0]
        if sigma_Y>0 and (sigma_Y_err/sigma_Y)<max_rel_error:
            return sigma_Y
    except:
        pass
    return np.nan

# ---------------------------
# CSV loader
# ---------------------------
def load_csv_arrays(fn):
    with open(fn,'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        i_sr   = header.index('shear_rate')
        i_sy   = header.index('sigma_xy_mean')
        sr,sy  = [],[]
        for row in reader:
            if not row or row[0].startswith('#'): continue
            sr.append(float(row[i_sr]))
            sy.append(float(row[i_sy]))
    return np.array(sr), np.array(sy)

# ---------------------------
# Load shear‐stress data
# ---------------------------
data_dir = '../Fixed_phi/shear_stress'
files    = glob.glob(os.path.join(data_dir,'shear_stress_nr_*_beta_*.csv'))

# parse unique α and β
alpha_list = sorted({float(re.search(r"nr_([\d.]+)_beta",f).group(1)) for f in files})
beta_list  = sorted({float(re.search(r"beta_([\d.]+)\.csv$",f).group(1)) for f in files})

# build nested dict
data = {a:{} for a in alpha_list}
for f in files:
    ma = re.search(r"nr_([\d.]+)_beta",f)
    mb = re.search(r"beta_([\d.]+)\.csv$",f)
    if not (ma and mb): continue
    a = float(ma.group(1)); b = float(mb.group(1))
    data[a][b] = load_csv_arrays(f)

# compute yield_matrix
yield_matrix = np.full((len(beta_list),len(alpha_list)), np.nan)
for i,b in enumerate(beta_list):
    for j,a in enumerate(alpha_list):
        if b in data[a]:
            sr,st = data[a][b]
            yield_matrix[i,j] = compute_yield_stress(sr, st)

# ---------------------------
# Compute PDI and CV matrices
# ---------------------------
R0 = 0.5
pdi_matrix = np.zeros_like(yield_matrix)
for i,b in enumerate(beta_list):
    for j,a in enumerate(alpha_list):
        denom = (a+(1-a)*b**3)**(1/3)
        RA    = R0/denom
        RB    = np.sqrt(2)*RA
        RC    = b*RA
        RD    = np.sqrt(2)*RC
        fA,fB = a/2, a/2
        fC,fD = (1-a)/2, (1-a)/2
        Rs, fs = [RA,RB,RC,RD], [fA,fB,fC,fD]
        R1 = sum(fi*Ri for fi,Ri in zip(fs,Rs))
        R2 = sum(fi*Ri**2 for fi,Ri in zip(fs,Rs))
        pdi_matrix[i,j] = R2/(R1**2)
cv_matrix = np.sqrt(pdi_matrix - 1)*100  # CV in %

# ---------------------------
# Restrict α∈[0.1,0.9]
# ---------------------------
alpha_arr = np.array(alpha_list)
mask      = (alpha_arr>=0.1)&(alpha_arr<=0.9)
α_plot    = alpha_arr[mask]
Y_sub     = yield_matrix[:,mask]
PDI_sub   = pdi_matrix[:,mask]
CV_sub    = cv_matrix[:,mask]

# ---------------------------
# Color mapping for α
# ---------------------------
norm   = Normalize(vmin=0.1, vmax=0.9)
cmap   = cm.viridis
mapp   = cm.ScalarMappable(norm=norm, cmap=cmap)
mapp.set_array([])

# ---------------------------
# Markers for each β
# ---------------------------
markers = [
    'o', 's', 'D', '^', 'v', 'P', 'X', '*',   # your original 8
    'h', 'H', '<', '>', 'd', 'p', '8',         # 8 more
    '1', '2', '3', '4', '+'                    # final 4 to make 20
]

beta_markers = {b: markers[i % len(markers)] for i,b in enumerate(beta_list)}

fig = plt.figure(figsize=(12, 5))
ax1 = plt.subplot2grid((1, 2), (0, 0))  # (a)
ax2 = plt.subplot2grid((1, 2), (0, 1))  # (b)
fig.subplots_adjust(left=0.075, right=0.98,
                    bottom=0.12, top=0.90,
                    wspace=0.95, hspace=0.0)

# …now do all your plotting…


# panel (a): σ_Y vs PDI
for i,b in enumerate(beta_list):
    x = PDI_sub[i,:]
    y = Y_sub[i,:]
    valid = np.isfinite(y)&(y>0)
    ax1.scatter(
        x[valid], y[valid],
        c=mapp.to_rgba(α_plot[valid]),
        marker=beta_markers[b],
        s=60, edgecolor='k', linewidth=0.8, alpha=0.9
    )
ax1.set_xlabel(r'$\mathrm{PDI}$', fontsize=fontsize)
ax1.set_ylabel(r'$\sigma_Y$', fontsize=fontsize)
ax1.set_yscale('log')
ax1.tick_params(labelsize=labelsize, direction='in')
ax1.text(-0.15, 1.05, r'\textbf{a}', transform=ax1.transAxes,
         fontsize=fontsize, fontweight='bold')
ax1.set_xlim(1.02, 1.16)

# panel (b): σ_Y vs CV%
for i,b in enumerate(beta_list):
    x = CV_sub[i,:]
    y = Y_sub[i,:]
    valid = np.isfinite(y)&(y>0)
    ax2.scatter(
        x[valid], y[valid],
        c=mapp.to_rgba(α_plot[valid]),
        marker=beta_markers[b],
        s=60, edgecolor='k', linewidth=0.8, alpha=0.9
    )
ax2.set_yscale('log')
ax2.set_xlabel(r'$\mathrm{CV}\,(\%)$', fontsize=fontsize)
ax2.tick_params(labelsize=labelsize, direction='in')
ax2.text(-0.15, 1.05, r'\textbf{b}', transform=ax2.transAxes,
         fontsize=fontsize, fontweight='bold')
ax2.set_xlim(15, 42)
# colorbar for α
cbar = fig.colorbar(mapp, ax=(ax1, ax2), pad=0.02)
cbar.set_label(r'$\alpha=N_a/N$', fontsize=fontsize)
cbar.ax.tick_params(labelsize=labelsize)

# legend for β markers
legend_elems = [
    Line2D([0],[0], marker=beta_markers[b], color='k', linestyle='None',
           markersize=10, label=rf'${b:.2f}$')
    for b in beta_list
]
ax1.legend(handles=legend_elems, title=r'$\beta$', 
           fontsize=labelsize, title_fontsize=labelsize,
           frameon=False, loc='lower right', ncol=2,  
           bbox_to_anchor=(1.75, 0.10),columnspacing = 0.2)

plt.savefig('Yield_PDI_CV.png', dpi=300)
plt.show()
