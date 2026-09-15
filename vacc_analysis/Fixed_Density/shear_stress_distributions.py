#!/usr/bin/env python3
"""Signed shear-stress PDFs for Fixed_Density (phi=0.69).

sigma = |P_xy| on the latter half of stresslog.h5.
"""
import os

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import signac
from scipy.stats import gaussian_kde

fig_output_dir = "figures/shear_stress_pdfs"
data_output_dir = "data/shear_stress_pdfs"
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
    "/users/a/s/ashee/Jamming/Active_Passive_Mixtures/Fixed_Density/"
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
fixed_phi = 0.69

for pwr in np.arange(-6, -2 + 1, 1):
    shear_power = float(pwr)
    sr = 10.0 ** shear_power
    for number_ratio in np.arange(0.0, 1.0 + 0.1, 0.1):
        number_ratio_val = round(float(number_ratio), 2)
        for size_ratio in np.logspace(np.log10(0.5), np.log10(2.0), 20):
            size_ratio_val = round(float(size_ratio), 2)
            tails = []
            for job in project.find_jobs(
                {
                    "phi": {"$near": fixed_phi},
                    "shear": {"$near": shear_power},
                    "size_ratio": {"$near": size_ratio_val},
                    "number_ratio": {"$near": number_ratio_val},
                    "Pe": {"$near": 10.0},
                }
            ):
                tail = get_sigma_tail(job)
                if tail is not None:
                    tails.append(tail)
            if tails:
                Distributions[(number_ratio_val, size_ratio_val, sr)] = np.concatenate(tails)

for (number_ratio_val, size_ratio_val), _ in sorted(
    {((nr, s), None) for (nr, s, _) in Distributions}
):
    fig, ax = plt.subplots(figsize=(6, 5))
    srs = sorted(
        sr
        for (nr, s, sr) in Distributions
        if nr == number_ratio_val and s == size_ratio_val
    )
    for i, sr in enumerate(srs):
        data = Distributions[(number_ratio_val, size_ratio_val, sr)]
        span = float(np.ptp(data))
        if not np.isfinite(span) or span <= 0:
            continue
        kde = gaussian_kde(data, bw_method="scott")
        x = np.linspace(data.min(), data.max(), 2000)
        pdf = kde(x)
        df = pd.DataFrame({"sigma_xy": x, "pdf": pdf})
        csv_fname = (
            f"phi_nr_{number_ratio_val:.2f}_size_{size_ratio_val:.2f}_sr_{sr:.1e}.csv"
        )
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
    ax.set_xscale("linear")
    ax.set_yscale("linear")
    ax.set_xlabel(r"$\sigma_{xy}$", fontsize=fontsize)
    ax.set_ylabel("PDF", fontsize=fontsize)
    ax.set_title(
        rf"$\phi={fixed_phi:.2f},\ \alpha={number_ratio_val:.2f},\ \beta={size_ratio_val:.2f}$",
        fontsize=fontsize,
    )
    ax.tick_params(labelsize=labelsize, direction="in", top=True, right=True)
    ax.minorticks_on()
    ax.grid(True, which="both", linestyle="--", lw=0.5)
    ax.legend(title=r"$\dot\gamma$", fontsize=labelsize - 2, title_fontsize=labelsize - 2)
    fig.tight_layout()
    fig_name = f"stress_pdf_nr_{number_ratio_val:.2f}_size_{size_ratio_val:.2f}.png"
    fig.savefig(os.path.join(fig_output_dir, fig_name), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {fig_name}")

print("Done: all CSVs and figures written.")
