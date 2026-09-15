#!/usr/bin/env python3
"""Size-recast contacts, Morse pair forces, and g(r).

Fixes in the old contact script:
  * signac filter keys were 'sp.number_ratio' (matched nothing)
  * distances used Euclidean norms without Lees-Edwards wrap
  * neighbor list double-counted coordination
  * GSD diameters are 1, so radii must be rebuilt from (alpha, beta)
  * used all frames, including the transient first half

Outputs support the manuscript negative-control (Z even in ln beta) and the
positive mechanical claim (large motile particles carry fewer but more
heavily loaded contacts).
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
from analysis_lib import latter_half, morse_force, particle_tables  # noqa: E402


def pair_stats(frames, radii, is_active, is_large):
    from freud.box import Box
    from freud.density import RDF
    from freud.locality import AABBQuery

    n = radii.shape[0]
    rmax_contact = float(2.05 * np.max(radii))
    box0 = Box.from_box(frames[0].configuration.box)
    rmax_rdf = min(5.0, 0.33 * min(box0.Lx, box0.Ly, box0.Lz))
    rdf_tot = RDF(bins=400, r_max=rmax_rdf)
    rdf_ll = RDF(bins=400, r_max=rmax_rdf)
    rdf_ss = RDF(bins=400, r_max=rmax_rdf)
    rdf_ls = RDF(bins=400, r_max=rmax_rdf)

    z_a, z_p, z_l, z_s = [], [], [], []
    load_a, load_p, load_l, load_s = [], [], [], []
    f_ll, f_ss, f_ls = [], [], []
    ov_ll, ov_ss, ov_ls = [], [], []

    pos_l = np.where(is_large)[0]
    pos_s = np.where(~is_large)[0]

    for fr in frames:
        pos = np.asarray(fr.particles.position, dtype=float)
        box = Box.from_box(fr.configuration.box)
        rdf_tot.compute(system=(box, pos), reset=False)
        if len(pos_l) > 1:
            rdf_ll.compute(system=(box, pos[pos_l]), reset=False)
        if len(pos_s) > 1:
            rdf_ss.compute(system=(box, pos[pos_s]), reset=False)
        if len(pos_l) and len(pos_s):
            rdf_ls.compute(system=(box, pos[pos_l]), query_points=pos[pos_s], reset=False)

        nlist = AABBQuery(box, pos).query(pos, dict(r_max=rmax_contact, exclude_ii=True)).toNeighborList()
        z = np.zeros(n, dtype=int)
        load = np.zeros(n, dtype=float)
        seen = set()
        for i, j in zip(nlist.query_point_indices, nlist.point_indices):
            i, j = int(i), int(j)
            if j <= i:
                continue
            key = (i, j)
            if key in seen:
                continue
            seen.add(key)
            rij = np.asarray(box.wrap(pos[j] - pos[i]), dtype=float)
            dist = float(np.linalg.norm(rij))
            r0 = float(radii[i] + radii[j])
            if dist > r0 or dist < 1e-12:
                continue
            z[i] += 1
            z[j] += 1
            fmag = float(morse_force(dist, r0))
            load[i] += fmag
            load[j] += fmag
            ov = r0 - dist
            li, lj = bool(is_large[i]), bool(is_large[j])
            if li and lj:
                f_ll.append(fmag)
                ov_ll.append(ov)
            elif (not li) and (not lj):
                f_ss.append(fmag)
                ov_ss.append(ov)
            else:
                f_ls.append(fmag)
                ov_ls.append(ov)

        z_a.append(float(np.mean(z[is_active])) if np.any(is_active) else np.nan)
        z_p.append(float(np.mean(z[~is_active])) if np.any(~is_active) else np.nan)
        z_l.append(float(np.mean(z[is_large])) if np.any(is_large) else np.nan)
        z_s.append(float(np.mean(z[~is_large])) if np.any(~is_large) else np.nan)
        load_a.append(float(np.mean(load[is_active])) if np.any(is_active) else np.nan)
        load_p.append(float(np.mean(load[~is_active])) if np.any(~is_active) else np.nan)
        load_l.append(float(np.mean(load[is_large])) if np.any(is_large) else np.nan)
        load_s.append(float(np.mean(load[~is_large])) if np.any(~is_large) else np.nan)

    def avg(xs):
        xs = np.asarray(xs, dtype=float)
        xs = xs[np.isfinite(xs)]
        return float(np.mean(xs)) if len(xs) else np.nan

    rdf = {
        "r": rdf_tot.bin_centers,
        "g_tot": rdf_tot.rdf,
        "g_ll": rdf_ll.rdf,
        "g_ss": rdf_ss.rdf,
        "g_ls": rdf_ls.rdf,
    }
    stats = {
        "Z_active": avg(z_a),
        "Z_passive": avg(z_p),
        "Z_large": avg(z_l),
        "Z_small": avg(z_s),
        "load_active": avg(load_a),
        "load_passive": avg(load_p),
        "load_large": avg(load_l),
        "load_small": avg(load_s),
        "f_ll": avg(f_ll),
        "f_ss": avg(f_ss),
        "f_ls": avg(f_ls),
        "ov_ll": avg(ov_ll),
        "ov_ss": avg(ov_ss),
        "ov_ls": avg(ov_ls),
        "n_contacts_ll": int(len(f_ll)),
        "n_contacts_ss": int(len(f_ss)),
        "n_contacts_ls": int(len(f_ls)),
    }
    return stats, rdf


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

    try:
        traj = gsd.hoomd.open(job.fn("trajectory.gsd"), "r")
        frames = list(traj)
    except Exception as exc:
        print(f"skip {job.id}: {exc}", flush=True)
        return None
    if len(frames) < 4:
        return None
    half = frames[latter_half(len(frames)):]
    # subsample to keep RDF/contacts cheap
    if len(half) > 20:
        idx = np.linspace(0, len(half) - 1, 20).astype(int)
        half = [half[i] for i in idx]
    alpha = float(job.sp.number_ratio)
    beta = float(job.sp.size_ratio)
    radii, is_active, is_large, _, _ = particle_tables(half[0], alpha, beta)
    try:
        stats, rdf = pair_stats(half, radii, is_active, is_large)
    except Exception as exc:
        print(f"pair failed {job.id}: {exc}", flush=True)
        return None
    row = {
        "jobid": job.id,
        "phi": round(float(job.sp.phi), 3),
        "beta": round(beta, 3),
        "alpha": round(alpha, 3),
        "shear": float(job.sp.shear),
        "idx": int(job.sp.get("idx", -1)),
    }
    row.update(stats)
    return row, rdf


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
    ap.add_argument("--outdir", default="data/pair_metrics")
    ap.add_argument("--phis", default="")
    ap.add_argument("--shears", default="-6.0")
    ap.add_argument("--alphas", default="")
    ap.add_argument("--betas", default="")
    ap.add_argument("--save-rdf", action="store_true")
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

    global PROJECT
    PROJECT = project
    if args.nproc > 1:
        from multiprocessing import Pool
        with Pool(args.nproc, initializer=_init_worker, initargs=(args.project,)) as pool:
            results = pool.map(process_job, job_ids, chunksize=1)
    else:
        results = [process_job(j) for j in jobs]

    rows = []
    rdf_acc = defaultdict(lambda: None)
    rdf_n = defaultdict(int)
    rdf_dir = os.path.join(args.outdir, "rdf")
    if args.save_rdf:
        os.makedirs(rdf_dir, exist_ok=True)

    for job, res in zip(jobs, results):
        if res is None:
            continue
        row, rdf = res
        rows.append(row)
        key = (row["phi"], row["alpha"], row["beta"], row["shear"])
        if rdf_acc[key] is None:
            rdf_acc[key] = {k: np.array(v, dtype=float) for k, v in rdf.items()}
        else:
            for k, v in rdf.items():
                if k == "r":
                    continue
                rdf_acc[key][k] += np.array(v, dtype=float)
        rdf_n[key] += 1

    if not rows:
        print("no successful jobs", flush=True)
        return
    out = os.path.join(args.outdir, "summary.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {out}", flush=True)

    if args.save_rdf:
        for key, rec in rdf_acc.items():
            n = rdf_n[key]
            phi, alpha, beta, shear = key
            path = os.path.join(rdf_dir, f"g_phi{phi:.2f}_a{alpha:.2f}_b{beta:.2f}_s{shear:.0f}.csv")
            with open(path, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["r", "g_tot", "g_ll", "g_ss", "g_ls"])
                r = rec["r"]
                for i in range(len(r)):
                    w.writerow([r[i], rec["g_tot"][i] / n, rec["g_ll"][i] / n,
                                rec["g_ss"][i] / n, rec["g_ls"][i] / n])


if __name__ == "__main__":
    main()
