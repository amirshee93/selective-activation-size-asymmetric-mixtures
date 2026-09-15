#!/usr/bin/env python3
"""Flow curves for Fixed_Density (phi=0.69, vary alpha and beta).

Mean shear stress is |<P_xy>|, never <|P_xy|>. HOOMD pressure tensor is
[xx, xy, xz, yy, yz, zz].
"""
import os
from collections import defaultdict

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import signac
from matplotlib import colormaps

DATA_DIR = "data/shear_stress"
FIG_DIR = "figures/shear_stress"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

project = signac.get_project(
    "/users/a/s/ashee/Jamming/Active_Passive_Mixtures/Fixed_Density/"
)


def get_sigma_xy(job):
    try:
        with h5py.File(job.fn("stresslog.h5"), "r") as f:
            tensor = np.asarray(
                f["hoomd-data/md/compute/ThermodynamicQuantities/pressure_tensor"][:, 1]
            )
        tail = tensor[len(tensor) // 2 :]
        return float(abs(np.mean(tail)))
    except Exception as e:
        print(f"Skipping {job.id}: {e}")
        return None


raw = defaultdict(list)
fixed_phi = 0.69
for job in project.find_jobs({"phi": {"$near": fixed_phi}}):
    if not job.isfile("stresslog.h5"):
        continue
    sigma = get_sigma_xy(job)
    if sigma is None:
        continue
    number_ratio = job.sp.get("number_ratio")
    beta = job.sp.get("size_ratio")
    rate = 10 ** job.sp.get("shear")
    raw[(number_ratio, beta)].append((rate, sigma))

for (number_ratio, beta), vals in raw.items():
    groups = defaultdict(list)
    for rate, sigma in vals:
        groups[rate].append(sigma)
    rows = []
    for rate in sorted(groups):
        sigs = groups[rate]
        mean = float(np.mean(sigs))
        sem = float(np.std(sigs, ddof=1) / np.sqrt(len(sigs))) if len(sigs) > 1 else 0.0
        rows.append(
            {
                "shear_rate": rate,
                "sigma_xy_mean": mean,
                "sigma_xy_sem": sem,
                "eta_mean": mean / rate,
                "eta_sem": sem / rate,
            }
        )
    df = pd.DataFrame(rows)
    fname = f"shear_stress_nr_{number_ratio:.2f}_beta_{beta:.2f}.csv"
    path = os.path.join(DATA_DIR, fname)
    df.to_csv(path, index=False)
    print(f"Saved data for nr={number_ratio:.2f}, beta={beta:.2f} -> {path}")

cmap = colormaps["tab10"]
markers = ["o", "s", "^", "D", "v", "<", ">", "p", "*", "h"]
for beta in sorted({b for _, b in raw}):
    plt.figure(figsize=(6, 4))
    nrs = sorted({nr for nr, b in raw if b == beta})
    for j, nr in enumerate(nrs):
        csv_file = os.path.join(DATA_DIR, f"shear_stress_nr_{nr:.2f}_beta_{beta:.2f}.csv")
        if not os.path.isfile(csv_file):
            continue
        df = pd.read_csv(csv_file)
        plt.errorbar(
            df["shear_rate"],
            df["sigma_xy_mean"],
            yerr=df["sigma_xy_sem"],
            fmt=markers[j % len(markers)],
            label=rf"$\alpha={nr:.2f}$",
        )
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(r"$\dot{\gamma}$")
    plt.ylabel(r"$\sigma_{xy}$")
    plt.title(rf"$\phi={fixed_phi:.2f},\ \beta={beta:.2f}$")
    plt.legend(fontsize=7)
    plt.grid(which="both", linestyle="--", linewidth=0.5)
    png = os.path.join(FIG_DIR, f"stress_beta_{beta:.2f}.png")
    plt.savefig(png, dpi=300)
    plt.close()
    print(f"Plotted: {png}")
