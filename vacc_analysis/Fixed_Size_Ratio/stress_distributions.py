#!/usr/bin/env python3
"""Signed shear-stress PDFs for Fixed_Size_Ratio (beta=1, vary phi and alpha)."""
import os

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import signac
from scipy.stats import gaussian_kde

fig_output_dir = "figures/stress_pdfs"
data_output_dir = "data/stress_pdfs"
os.makedirs(fig_output_dir, exist_ok=True)
os.makedirs(data_output_dir, exist_ok=True)

plt.rcParams["text.usetex"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams["font.family"] = "DejaVu Sans"
fontsize = 16
labelsize = 12
marker_styles = ["o", "s", "^", "D", "v", "<", ">", "p", "*", "h"]
colors = plt.cm.tab10.colors

project = signac.get_project(
    "/users/a/s/ashee/Jamming/Active_Passive_Mixtures/Fixed_Size_Ratio/"
)


def get_sigma_tail(job):
    try:
        with h5py.File(job.fn("stresslog.h5"), "r") as f:
            p_xy = np.asarray(
                f["hoomd-data/md/compute/ThermodynamicQuantities/pressure_tensor"][:, 1]
            )
        return np.abs(p_xy[len(p_xy) // 2 :])
    except Exception as e:
        print(f"Failed {job.id}: {e}")
        return None


Distributions = {}
for pwr in np.arange(-6, -2 + 1, 1):
    shear_power = float(pwr)
    sr = 10.0 ** shear_power
    for phi in np.arange(0.60, 0.72 + 0.01, 0.01):
        phi_val = float(round(phi, 2))
        for alpha in np.arange(0.00, 0.50 + 0.05, 0.05):
            alpha_val = float(round(alpha, 2))
            tails = []
            for job in project.find_jobs(
                {
                    "phi": {"$near": phi_val},
                    "shear": {"$near": shear_power},
                    "size_ratio": {"$near": 1.0},
                    "number_ratio": {"$near": alpha_val},
                    "Pe": {"$near": 10.0},
                }
            ):
                tail = get_sigma_tail(job)
                if tail is not None:
                    tails.append(tail)
            if tails:
                Distributions[(phi_val, alpha_val, sr)] = np.concatenate(tails)

for (phi_val, alpha_val), _ in sorted({((p, a), None) for (p, a, _) in Distributions}):
    fig, ax = plt.subplots(figsize=(6, 5))
    srs = sorted(sr for (p, a, sr) in Distributions if p == phi_val and a == alpha_val)
    for i, sr in enumerate(srs):
        data = Distributions[(phi_val, alpha_val, sr)]
        span = float(np.ptp(data))
        if not np.isfinite(span) or span <= 0:
            continue
        kde = gaussian_kde(data, bw_method="scott")
        x = np.linspace(data.min(), data.max(), 2000)
        pdf = kde(x)
        df = pd.DataFrame({"sigma_xy": x, "pdf": pdf})
        csv_fname = f"phi_{phi_val:.2f}_alpha_{alpha_val:.2f}_sr_{sr:.1e}.csv"
        df.to_csv(os.path.join(data_output_dir, csv_fname), index=False)
        print(f"Saved CSV: {csv_fname}")
        ax.plot(
            x,
            pdf,
            label=rf"$\dot\gamma={sr:.1e}$",
            color=colors[i % len(colors)],
            marker=marker_styles[i % len(marker_styles)],
            markevery=20,
            linewidth=1,
            markersize=6,
        )
    ax.set_xlabel(r"$\sigma_{xy}$", fontsize=fontsize)
    ax.set_ylabel("PDF", fontsize=fontsize)
    ax.set_title(rf"$\phi={phi_val:.2f},\ \alpha={alpha_val:.2f},\ \beta=1$", fontsize=fontsize)
    ax.legend(fontsize=labelsize - 2)
    fig.tight_layout()
    fig.savefig(
        os.path.join(fig_output_dir, f"stress_pdf_phi_{phi_val:.2f}_alpha_{alpha_val:.2f}.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

print("Done.")
