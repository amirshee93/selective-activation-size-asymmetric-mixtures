#!/usr/bin/env python3
"""Initialize random-activation jobs at the same (phi, alpha, beta) as selective runs.

Motility is assigned uniformly at random, independent of radius. Size classes are
the same as the selective protocol (set1 = would-be active species at that beta,
set2 = would-be passive species). Type names match vacc_analysis.analysis_lib.
"""
from __future__ import annotations

import argparse
import math

import gsd.hoomd
import numpy as np
import signac

R0 = 0.5
TYPES = [
    "set1_small_active",
    "set1_small_passive",
    "set1_big_active",
    "set1_big_passive",
    "set2_small_active",
    "set2_small_passive",
    "set2_big_active",
    "set2_big_passive",
]


def radii(alpha, beta, r0=R0):
    rA = r0 / (alpha + (1.0 - alpha) * beta**3) ** (1.0 / 3.0)
    return rA, math.sqrt(2.0) * rA, beta * rA, math.sqrt(2.0) * beta * rA


def init(job):
    if job.doc.get("initialized") and job.isfile("initial.gsd"):
        return False
    N = int(job.sp.N)
    alpha = float(job.sp.number_ratio)
    beta = float(job.sp.size_ratio)
    phi = float(job.sp.phi)
    rng = np.random.default_rng(1000 + int(job.sp.idx))
    n_set1 = int(round(alpha * N))
    n_set2 = N - n_set1
    n1s, n1b = n_set1 // 2, n_set1 - n_set1 // 2
    n2s, n2b = n_set2 // 2, n_set2 - n_set2 // 2
    rA, rB, rC, rD = radii(alpha, beta)
    vol = (4.0 / 3.0) * math.pi * (n1s * rA**3 + n1b * rB**3 + n2s * rC**3 + n2b * rD**3)
    L = (vol / phi) ** (1.0 / 3.0)

    n_active = int(round(alpha * N))
    active_mask = np.zeros(N, dtype=bool)
    active_mask[rng.choice(N, n_active, replace=False)] = True

    typeid = np.empty(N, dtype=np.uint32)
    sl = 0
    for n, base in ((n1s, 0), (n1b, 2), (n2s, 4), (n2b, 6)):
        for j in range(n):
            k = sl + j
            typeid[k] = base if active_mask[k] else base + 1
        sl += n

    frame = gsd.hoomd.Frame()
    frame.configuration.box = [L, L, L, 0, 0, 0]
    frame.particles.N = N
    frame.particles.types = TYPES
    frame.particles.typeid = typeid
    frame.particles.position = rng.uniform(-L / 2, L / 2, size=(N, 3))
    q = rng.normal(size=(N, 4))
    q /= np.linalg.norm(q, axis=1)[:, None]
    frame.particles.orientation = q
    with gsd.hoomd.open(job.fn("initial.gsd"), "w") as traj:
        traj.append(frame)
    total_strain = 10.0
    gdot = 10.0 ** float(job.sp.shear)
    job.document["initialized"] = True
    job.document["L"] = float(L)
    job.document["totalsteps"] = int(total_strain / gdot / float(job.sp.dt))
    job.document["protocol"] = "random"
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    project = signac.init_project()
    if args.smoke:
        grid = [(0.68, 0.5, 0.50, -4.0, 0)]
    else:
        grid = [
            (phi, 0.5, beta, shear, idx)
            for phi in (0.68, 0.69, 0.70)
            for beta in (0.50, 0.54, 0.96, 1.04, 1.86, 2.00)
            for shear in (-6.0, -5.0, -4.0, -3.0, -2.0)
            for idx in range(5)
        ]
    n = 0
    for phi, alpha, beta, shear, idx in grid:
        sp = {
            "shear": float(shear),
            "kT": 1.0e-4,
            "phi": float(phi),
            "Pe": 10.0,
            "N": 1000,
            "dt": 0.01,
            "number_ratio": float(alpha),
            "size_ratio": float(beta),
            "idx": int(idx),
            "protocol": "random",
        }
        job = project.open_job(sp).init()
        init(job)
        n += 1
    print(f"initialized {n} random-activation jobs in {project.path}")


if __name__ == "__main__":
    main()
