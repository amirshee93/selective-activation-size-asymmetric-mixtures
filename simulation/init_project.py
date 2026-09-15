#!/usr/bin/env python3
"""Initialize selective-activation signac jobs for the Nature Physics manuscript.

Default sweep matches Methods: Pe=10, N=1000, dt=0.01, kT=1e-4,
shear = log10(gammadot) in {-6,...,-2}, five replicas.
Pass --smoke for a tiny local test.
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import signac
import gsd.hoomd

R0 = 0.5
TYPES = ["A", "B", "C", "D"]


def radii(alpha, beta, r0=R0):
    rA = r0 / (alpha + (1.0 - alpha) * beta**3) ** (1.0 / 3.0)
    rB = math.sqrt(2.0) * rA
    rC = beta * rA
    rD = math.sqrt(2.0) * rC
    return rA, rB, rC, rD


def counts(N, alpha):
    n_active = int(round(alpha * N))
    n_passive = N - n_active
    nA = n_active // 2
    nB = n_active - nA
    nC = n_passive // 2
    nD = n_passive - nC
    return nA, nB, nC, nD


def init(job):
    if job.doc.get("initialized") and job.isfile("initial.gsd"):
        return False
    N = int(job.sp.N)
    alpha = float(job.sp.number_ratio)
    beta = float(job.sp.size_ratio)
    phi = float(job.sp.phi)
    nA, nB, nC, nD = counts(N, alpha)
    rA, rB, rC, rD = radii(alpha, beta)
    vol = (4.0 / 3.0) * math.pi * (nA * rA**3 + nB * rB**3 + nC * rC**3 + nD * rD**3)
    L = (vol / phi) ** (1.0 / 3.0)
    rng = np.random.default_rng(int(job.sp.idx) + 17)
    typeid = np.array([0] * nA + [1] * nB + [2] * nC + [3] * nD, dtype=np.uint32)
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
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true", help="one state point, one replica")
    args = p.parse_args()
    project = signac.init_project()
    if args.smoke:
        phis = [0.68]
        alphas = [0.5]
        betas = [0.50]
        shears = [-4.0]
        replicas = [0]
    else:
        phis = np.round(np.linspace(0.60, 0.80, 21), 2)
        alphas = np.round(np.linspace(0.0, 1.0, 11), 2)
        betas = np.round(np.logspace(math.log10(0.5), math.log10(2.0), 15), 2)
        shears = [-6.0, -5.0, -4.0, -3.0, -2.0]
        replicas = range(5)
    n = 0
    for phi in phis:
        for alpha in alphas:
            for beta in betas:
                for shear in shears:
                    for idx in replicas:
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
                        }
                        job = project.open_job(sp).init()
                        init(job)
                        n += 1
    print(f"initialized {n} jobs in {project.path}")


if __name__ == "__main__":
    main()
