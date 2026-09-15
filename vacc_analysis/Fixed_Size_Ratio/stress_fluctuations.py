#!/usr/bin/env python3
"""Signed stress moments for Fixed_Size_Ratio (beta=1)."""
from collections import defaultdict
import os

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import signac
from matplotlib import colormaps
from scipy.stats import kurtosis, skew

data_output_dir = "data/stress_fluctuations"
fig_output_dir = "figures/stress_fluctuations"
os.makedirs(data_output_dir, exist_ok=True)
os.makedirs(fig_output_dir, exist_ok=True)

plt.rcParams["text.usetex"] = False
project = signac.get_project(
    "/users/a/s/ashee/Jamming/Active_Passive_Mixtures/Fixed_Size_Ratio/"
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
        print(f"Error reading {job.id}: {e}")
        return None


Results = defaultdict(list)
for shearpower in np.arange(-6.0, -2.0 + 1.0, 1.0):
    shear_rate = 10**shearpower
    for phi in np.arange(0.60, 0.72 + 0.01, 0.01):
        phi_val = float(round(phi, 2))
        for number_ratio in np.arange(0.00, 0.50 + 0.05, 0.05):
            nr = float(round(number_ratio, 2))
            stats_list = []
            for job in project.find_jobs(
                {
                    "phi": {"$near": phi_val},
                    "shear": {"$near": shearpower},
                    "size_ratio": {"$near": 1.0},
                    "number_ratio": {"$near": nr},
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

            Results[(phi_val, nr)].append(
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

for (phi, nr), data in Results.items():
    cols = list(zip(*data))
    df = pd.DataFrame(
        {
            "Shear Rate": cols[0],
            "Mean Stress": cols[1],
            "SEM Mean": cols[2],
            "Variance": cols[3],
            "SEM Variance": cols[4],
            "Skewness": cols[5],
            "SEM Skewness": cols[6],
            "Kurtosis": cols[7],
            "SEM Kurtosis": cols[8],
        }
    )
    fname = f"shear_stats_phi_{phi:.2f}_alpha_{nr:.2f}.csv"
    df.to_csv(os.path.join(data_output_dir, fname), index=False)
    print(f"Saved {fname}")

print("All done.")
