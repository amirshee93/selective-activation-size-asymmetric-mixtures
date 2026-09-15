#!/usr/bin/env python3
"""Species-resolved nonaffine dynamics supporting the cage-breaking claim.

For each job, using Lees-Edwards-subtracted displacements on the latter half
of the trajectory:

  * nonaffine MSD of active/passive and large/small classes
  * self-overlap Q(t) = <Theta(a - |u|)>
  * Falk-Langer D^2_min (local nonaffine cage-relative displacement)

This is the dynamical counterpart of Main Fig. 3/4: small motile particles
should show large MSD / small Q / large D2min when they fluidize the glass;
large motile particles should remain caged.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np
import signac

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analysis_lib import latter_half, nonaffine_displacements, particle_tables  # noqa: E402

A_OVERLAP = 0.3
D2MIN_SCALE = 1.4


def _mean_last(msd):
    return float(msd[-1]) if len(msd) else np.nan


def msd_of(u, mask):
    if mask is None:
        d2 = np.sum(u * u, axis=-1)
    else:
        if not np.any(mask):
            return np.full(u.shape[0], np.nan)
        d2 = np.sum(u[:, mask, :] ** 2, axis=-1)
    return np.mean(d2, axis=1)


def overlap_of(u, mask, a=A_OVERLAP):
    disp = np.linalg.norm(u[:, mask, :], axis=-1) if mask is not None else np.linalg.norm(u, axis=-1)
    return np.mean(disp < a, axis=1)


def d2min_frame(pos0, pos1, box, radii, cutoff_scale=D2MIN_SCALE):
    """Falk-Langer D^2_min between two wrapped snapshots."""
    from freud.box import Box
    from freud.locality import AABBQuery

    n = pos0.shape[0]
    fbox = Box.from_box(box)
    rmax = float(cutoff_scale * 2.0 * np.max(radii))
    nlist = AABBQuery(fbox, pos0).query(pos0, dict(r_max=rmax, exclude_ii=True)).toNeighborList()
    neigh = defaultdict(list)
    for i, j in zip(nlist.query_point_indices, nlist.point_indices):
        if j <= i:
            continue
        rij0 = np.asarray(fbox.wrap(pos0[j] - pos0[i]))
        if np.linalg.norm(rij0) > cutoff_scale * (radii[i] + radii[j]):
            continue
        neigh[int(i)].append(int(j))
        neigh[int(j)].append(int(i))

    out = np.full(n, np.nan)
    pos1 = np.asarray(pos1)
    pos0 = np.asarray(pos0)
    for i, js in neigh.items():
        if len(js) < 3:
            continue
        X = np.vstack([np.asarray(fbox.wrap(pos0[j] - pos0[i])) for j in js])
        Y = np.vstack([np.asarray(fbox.wrap(pos1[j] - pos1[i])) for j in js])
        # Y ≈ X E^T  =>  E^T = lstsq(X, Y)
        try:
            ET, *_ = np.linalg.lstsq(X, Y, rcond=None)
        except np.linalg.LinAlgError:
            continue
        resid = Y - X @ ET
        out[i] = float(np.mean(np.sum(resid * resid, axis=1)))
    return out


PROJECT = None


def _init_worker(project_path):
    global PROJECT
    import signac as _signac
    PROJECT = _signac.get_project(project_path)


def process_job(job):
    if isinstance(job, str):
        job = PROJECT.open_job(id=job)
    if not job.isfile("trajectory.gsd"):
        return None
    import gsd.hoomd
    from freud.box import Box  # noqa: F401  (import check)

    try:
        traj = gsd.hoomd.open(job.fn("trajectory.gsd"), "r")
        frames = list(traj)
    except Exception as exc:
        print(f"skip {job.id}: {exc}", flush=True)
        return None
    nfr = len(frames)
    if nfr < 8:
        return None

    i0 = latter_half(nfr)
    half = frames[i0:]
    alpha = float(job.sp.number_ratio)
    beta = float(job.sp.size_ratio)
    gdot = 10.0 ** float(job.sp.shear)
    dt = float(job.sp.dt)
    radii, is_active, is_large, _, _ = particle_tables(half[0], alpha, beta)
    u = nonaffine_displacements(half, gdot, dt)
    t_steps = np.array([int(fr.configuration.step) for fr in half], dtype=float)
    time = (t_steps - t_steps[0]) * dt

    masks = {
        "all": np.ones(len(radii), dtype=bool),
        "active": is_active,
        "passive": ~is_active,
        "large": is_large,
        "small": ~is_large,
    }
    msd = {k: msd_of(u, m) for k, m in masks.items()}
    q = {k: overlap_of(u, m) for k, m in masks.items()}

    # D2min: first vs last of the latter half
    box0 = half[0].configuration.box
    pos0 = np.asarray(half[0].particles.position)
    pos1 = np.asarray(half[-1].particles.position)
    try:
        d2 = d2min_frame(pos0, pos1, box0, radii)
    except Exception as exc:
        print(f"d2min failed {job.id}: {exc}", flush=True)
        d2 = np.full(len(radii), np.nan)

    def masked_mean(arr, m):
        v = arr[m]
        v = v[np.isfinite(v)]
        return float(np.mean(v)) if len(v) else np.nan

    tmax = float(time[-1]) if len(time) else np.nan
    row = {
        "jobid": job.id,
        "phi": round(float(job.sp.phi), 3),
        "beta": round(beta, 3),
        "alpha": round(alpha, 3),
        "shear": float(job.sp.shear),
        "gdot": gdot,
        "idx": int(job.sp.get("idx", -1)),
        "t_max": tmax,
    }
    for k in masks:
        row[f"msd_{k}"] = _mean_last(msd[k])
        row[f"q_{k}"] = float(q[k][-1]) if len(q[k]) else np.nan
        row[f"d2min_{k}"] = masked_mean(d2, masks[k])
        if np.isfinite(tmax) and tmax > 0 and np.isfinite(row[f"msd_{k}"]):
            row[f"D_{k}"] = row[f"msd_{k}"] / (6.0 * tmax)
        else:
            row[f"D_{k}"] = np.nan
    return row, time, msd, q


def keep_job(job, args):
    phi = round(float(job.sp.phi), 3)
    beta = round(float(job.sp.size_ratio), 3)
    alpha = round(float(job.sp.number_ratio), 3)
    shear = float(job.sp.shear)
    if args.phis and phi not in args.phis:
        return False
    if args.shears and shear not in args.shears:
        return False
    if args.alphas and alpha not in args.alphas:
        return False
    if args.betas and beta not in args.betas:
        return False
    return True


def parse_floats(s):
    if not s:
        return None
    return [float(x) for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--outdir", default="data/species_dynamics")
    ap.add_argument("--phis", default="")
    ap.add_argument("--shears", default="-6.0")
    ap.add_argument("--alphas", default="")
    ap.add_argument("--betas", default="")
    ap.add_argument("--timeseries", action="store_true")
    ap.add_argument("--nproc", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    args = ap.parse_args()
    args.phis = parse_floats(args.phis)
    args.shears = parse_floats(args.shears)
    args.alphas = parse_floats(args.alphas)
    args.betas = parse_floats(args.betas)

    project = signac.get_project(args.project)
    jobs = [j for j in project if keep_job(j, args) and j.isfile("trajectory.gsd")]
    job_ids = [j.id for j in jobs]
    print(f"jobs to process: {len(jobs)}", flush=True)
    os.makedirs(args.outdir, exist_ok=True)

    rows = []
    global PROJECT
    PROJECT = project
    if args.nproc > 1:
        from multiprocessing import Pool

        with Pool(args.nproc, initializer=_init_worker, initargs=(args.project,)) as pool:
            results = pool.map(process_job, job_ids, chunksize=1)
    else:
        results = [process_job(j) for j in jobs]

    ts_dir = os.path.join(args.outdir, "timeseries")
    if args.timeseries:
        os.makedirs(ts_dir, exist_ok=True)

    for job, res in zip(jobs, results):
        if res is None:
            continue
        row, time, msd, q = res
        rows.append(row)
        if args.timeseries:
            beta, phi, alpha, shear = row["beta"], row["phi"], row["alpha"], row["shear"]
            if row["idx"] != 0:
                continue
            path = os.path.join(ts_dir, f"phi{phi:.2f}_a{alpha:.2f}_b{beta:.2f}_s{shear:.0f}.csv")
            with open(path, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["t", "msd_all", "msd_active", "msd_passive", "msd_large", "msd_small",
                            "q_all", "q_active", "q_passive", "q_large", "q_small"])
                for i, t in enumerate(time):
                    w.writerow([t, msd["all"][i], msd["active"][i], msd["passive"][i],
                                msd["large"][i], msd["small"][i],
                                q["all"][i], q["active"][i], q["passive"][i],
                                q["large"][i], q["small"][i]])

    if not rows:
        print("no successful jobs", flush=True)
        return
    keys = list(rows[0].keys())
    out = os.path.join(args.outdir, "summary.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {out}", flush=True)


if __name__ == "__main__":
    main()
