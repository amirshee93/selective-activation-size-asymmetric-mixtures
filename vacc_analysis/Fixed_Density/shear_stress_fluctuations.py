#!/usr/bin/env python3
"""Signed stress moments for Fixed_Density (phi=0.69).

sigma = -P_xy; do not fold the time series with abs().
"""
from collections import defaultdict

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import signac
from matplotlib import colormaps
from scipy.optimize import curve_fit
from scipy.stats import kurtosis, skew
import os

data_output_dir = "data/shear_stress_fluctuations"
fig_output_dir = "figures/shear_stress_fluctuations"
os.makedirs(data_output_dir, exist_ok=True)
os.makedirs(fig_output_dir, exist_ok=True)

plt.rcParams["text.usetex"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams["font.family"] = "DejaVu Sans"

project = signac.get_project(
    "/users/a/s/ashee/Jamming/Active_Passive_Mixtures/Fixed_Density/"
)


def get_sigma_stats(job):
    try:
        with h5py.File(job.fn("stresslog.h5"), "r") as f:
            p_xy = np.asarray(
                f["hoomd-data/md/compute/ThermodynamicQuantities/pressure_tensor"][:, 1]
            )
        tail = -p_xy[len(p_xy) // 2 :]
        return tail.mean(), tail.var(), skew(tail), kurtosis(tail, fisher=False)
    except Exception as e:
        print(f"Error reading stresslog.h5 for job {job.id}: {e}")
        return None


def herschel_bulkley_model(shear_rate, sigma_Y, k, n):
    return sigma_Y + k * shear_rate**n


def check_saturation(shear_rates, stresses, threshold=1.5):
    idx = np.argsort(shear_rates)
    s = np.array(stresses)[idx]
    rel = np.abs(np.diff(s[:3]) / s[:2])
    return np.all(rel < threshold)


fixed_phi = 0.69
Results = defaultdict(list)

for shearpower in np.arange(-6.0, -2.0 + 1.0, 1.0):
    shear_rate = 10**shearpower
    for size_ratio in np.logspace(np.log10(0.5), np.log10(2.0), 20):
        size_ratio_val = round(float(size_ratio), 2)
        for number_ratio in np.arange(0.0, 1.0 + 0.1, 0.1):
            number_ratio_val = round(float(number_ratio), 2)
            stats_list = []
            for job in project.find_jobs(
                {
                    "phi": {"$near": fixed_phi},
                    "shear": {"$near": shearpower},
                    "size_ratio": {"$near": size_ratio_val},
                    "number_ratio": {"$near": number_ratio_val},
                    "Pe": {"$near": 10.0},
                }
            ):
                out = get_sigma_stats(job)
                if out is not None:
                    stats_list.append(out)
            if not stats_list:
                continue
            arr = np.array(stats_list)
            means, vars_, sks, kus = arr.T

            def sem(a):
                return a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else 0.0

            Results[(number_ratio_val, size_ratio_val)].append(
                (
                    shear_rate,
                    means.mean(),
                    sem(means),
                    vars_.mean(),
                    sem(vars_),
                    sks.mean(),
                    sem(sks),
                    kus.mean(),
                    sem(kus),
                )
            )

for (nr, sratio), data in Results.items():
    cols = list(zip(*data))
    df = pd.DataFrame(
        {
            "Shear Rate": cols[0],
            "Mean Stress": cols[1],
            "SEM Mean": cols[2],
            "Variance": cols[3],
            "SEM Var": cols[4],
            "Skewness": cols[5],
            "SEM Skew": cols[6],
            "Kurtosis": cols[7],
            "SEM Kurt": cols[8],
        }
    )
    fname = f"stats_nr_{nr:.2f}_size_{sratio:.2f}.csv"
    df.to_csv(os.path.join(data_output_dir, fname), index=False)
    print(f"Saved {fname}")

fontsize = 14
marker_styles = ["o", "s", "^", "D", "v", "<", ">", "p", "*", "h"]
cmap = colormaps["tab10"]
size_ratios = sorted({sr for (_, sr) in Results})
for sratio in size_ratios:
    nrs = sorted(nr for (nr, sr) in Results if sr == sratio)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(rf"Stress moments ($\phi={fixed_phi:.2f}$, $\beta={sratio:.2f}$)", fontsize=16, y=0.95)
    for i, nr in enumerate(nrs):
        data = Results[(nr, sratio)]
        sr, m, sem_m, v, sem_v, sk, sem_sk, ku, sem_ku = zip(*data)
        sr = np.array(sr)
        color = cmap(i % 10)
        marker = marker_styles[i % len(marker_styles)]
        ax = axes[0, 0]
        ax.errorbar(sr, np.abs(m), yerr=sem_m, fmt=marker, color=color, label=rf"$\alpha={nr:.2f}$", capsize=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylabel(r"$|\langle\sigma_{xy}\rangle|$", fontsize=fontsize)
        ax = axes[0, 1]
        ax.errorbar(sr, v, yerr=sem_v, fmt=marker, color=color, capsize=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylabel(r"Var$(\sigma_{xy})$", fontsize=fontsize)
        ax = axes[1, 0]
        ax.errorbar(sr, sk, yerr=sem_sk, fmt=marker, color=color, capsize=3)
        ax.set_xscale("log")
        ax.set_ylabel("Skewness", fontsize=fontsize)
        ax = axes[1, 1]
        ax.errorbar(sr, ku, yerr=sem_ku, fmt=marker, color=color, capsize=3)
        ax.set_xscale("log")
        ax.set_ylabel("Kurtosis", fontsize=fontsize)
    axes[0, 0].legend(fontsize=8, loc="best")
    for ax in axes.flatten():
        ax.grid(True, which="both", linestyle="--", linewidth=0.5)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    outname = f"moments_size_{sratio:.2f}".replace(".", "_") + ".png"
    fig.savefig(os.path.join(fig_output_dir, outname), dpi=300)
    plt.close(fig)
    print(f"Saved plot {outname}")

print("All done.")
