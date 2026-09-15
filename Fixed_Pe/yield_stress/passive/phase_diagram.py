#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import AutoMinorLocator

# ——— Set Parameters ———
plt.rcParams['text.usetex']  = True
plt.rcParams['font.family']  = 'Helvetica'
fontsize = 18
labelsize = 15

def load_and_pivot(filename):
    # Load CSV with header, automatic dtype detection
    data = np.genfromtxt(filename, delimiter=',', names=True, dtype=None, encoding=None)

    # Extract sorted unique φ and size_ratio (β)
    phi_vals = np.unique(data['phi'])
    sr_vals  = np.unique(data['size_ratio'])
    phi_vals.sort()
    sr_vals.sort()

    # Build empty grid for σ_Y
    grid = np.full((sr_vals.size, phi_vals.size), np.nan)

    # Fill grid
    for φ, β, σY in zip(data['phi'], data['size_ratio'], data['yield_stress']):
        i = int(np.searchsorted(sr_vals, β))
        j = int(np.searchsorted(phi_vals, φ))
        grid[i, j] = σY

    return phi_vals, sr_vals, grid

def compute_edges_linear(x):
    # Uniform spacing assumed
    if x.size > 1:
        δ = np.diff(x).mean()
    else:
        δ = 0.01
    return np.concatenate(([x[0] - δ/2], x + δ/2))

def compute_log_edges(x):
    logx = np.log10(x)
    if logx.size > 1:
        δ = np.diff(logx).mean()
    else:
        δ = 0.01
    edges = np.concatenate(([logx[0] - δ/2], logx + δ/2))
    return 10**edges

def plot_yield_stress_heatmap(phi, β, σY_grid):
    # Compute cell edges
    phi_edges   = compute_edges_linear(phi)
    β_edges_lin = compute_log_edges(β)

    # Meshgrid for pcolormesh
    X, Y = np.meshgrid(phi_edges, β_edges_lin)

    # Color scaling
    positive = σY_grid[σY_grid > 0]
    vmin = 1e-5
    vmax = positive.max() if positive.size else vmin

    # Plot
    fig, ax = plt.subplots(figsize=(8, 6))
    pcm = ax.pcolormesh(X, Y, σY_grid, cmap="coolwarm",
                        norm=LogNorm(vmin=vmin, vmax=vmax),
                        shading="auto")

    ax.set_yscale("log")
    # Custom y-ticks
    ticks = np.linspace(0.5, 2.0, 16)
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"${t:.1f}$" for t in ticks])

    ax.set_xlabel(r"$\phi$",           fontsize=fontsize)
    ax.set_ylabel(r"$\beta = R_p/R_a$", fontsize=fontsize)
    ax.tick_params(labelsize=labelsize, direction='in',
                   which='both', top=True, right=True)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))

    # Annotations
    ax.text(0.62, 1.0, r'$\mathbf{Unjamming}$',
            fontsize=fontsize, va='top')
    ax.text(0.68, 1.0, r'$\mathbf{Jamming}$',
            fontsize=fontsize, va='top')

    # Colorbar
    cbar = plt.colorbar(pcm, ax=ax)
    cbar.set_label(r"$\sigma_Y$", fontsize=fontsize)
    cbar.ax.tick_params(direction='in', which='both',
                        labelsize=labelsize)

    plt.tight_layout()
    plt.savefig("yield_stress_heatmap.png", dpi=600)
    plt.show()
    plt.close()

if __name__ == "__main__":
    φ, β, σY = load_and_pivot("data.csv")
    plot_yield_stress_heatmap(φ, β, σY)
