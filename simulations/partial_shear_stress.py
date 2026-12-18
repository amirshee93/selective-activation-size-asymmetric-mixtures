#!/usr/bin/env python3
"""
Species-resolved (partial) shear stress for the four-component active mixture.

Splits the configurational shear stress into small-small, small-large and
large-large pair channels:

    sigma_xy = (1/V) sum_{i<j} x_ij F_ij,y
             = sigma_xy^SS + sigma_xy^SL + sigma_xy^LL

with S = {A, B} and L = {C, D}. Each pair virial is then split equally between
the two particles, so the mechanical load carried by each size class is

    sigma_xy^S = sigma_xy^SS + (1/2) sigma_xy^SL
    sigma_xy^L = sigma_xy^LL + (1/2) sigma_xy^SL

and sigma_xy^S + sigma_xy^L = sigma_xy.

Why this cannot come from stresslog.h5
--------------------------------------
ThermodynamicQuantities/pressure_tensor is already summed over all pairs.
The decomposition has to be rebuilt from configurations, so this script reads
the GSD trajectory and recomputes the truncated-shifted Morse pair forces using
exactly the radii from init_project.py.

Conventions
-----------
Radii            R_S = R0 / [alpha + (1-alpha) beta^3]^(1/3),
                 (R_A,R_B,R_C,R_D) = (1, sqrt2, beta, sqrt2 beta) R_S
Pair potential   U(r)  = U0 [ e^{-2k(r-r0)} - 2 e^{-k(r-r0)} ],  r0 = R_i + R_j
                 U_rep = U + U0 for r < r0, 0 otherwise,  U0 = eps/(e^{k r0}-1)^2
Force            f(r) = -dU/dr = 2 k U0 [ e^{-2k(r-r0)} - e^{-k(r-r0)} ] > 0 for r < r0
Virial           W_ab = sum_{i<j} r_ij,a F_ij,b,  r_ij = r_i - r_j
                 sigma_ab = W_ab / V

For overdamped Brownian dynamics there is no kinetic term in the off-diagonal
components, so W_xy/V should reproduce pressure_tensor[:,1] logged by HOOMD.
The --validate flag checks this against stresslog.h5.

Signed vs absolute
------------------
The three existing scripts do different things, which matters when comparing:

  shear_yield_stress.py         |<sigma_xy>|  (abs of the mean)   -- consistent
  shear_stress_fluctuations.py  moments of |sigma_xy|             -- folded
  shear_stress_distributions.py PDFs of |sigma_xy|                -- folded

Partial stresses are not individually sign-definite, and |a+b+c| != |a|+|b|+|c|,
so the decomposition is additive only for signed values. This script reports
signed means as the primary quantity, and writes both |<sigma>| and <|sigma|>
so each existing pipeline can be compared against the right one.

Usage
-----
    python partial_shear_stress.py --selftest
    python partial_shear_stress.py                      # whole plane at 1e-6
    python partial_shear_stress.py --alpha 0.5 --beta 1.600 --validate
    python partial_shear_stress.py --all-shear          # every shear rate
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import sys
from collections import defaultdict

import numpy as np

SQRT2 = math.sqrt(2.0)

# --------------------------------------------------------------------------
# Model definitions (must stay identical to init_project.py)
# --------------------------------------------------------------------------
R0_REF = 0.5
DEFAULT_SHEAR = -6.0          # log10(gammadot); the low-shear window of Fig. 2
KAPPA = 0.01
EPSILON = 1.0

SMALL_TYPES = ("A", "B")
LARGE_TYPES = ("C", "D")
PAIR_LABELS = ("SS", "SL", "LL")


def group_of_types(type_names):
    """Group index per type, resolved by NAME not by position in the list.

    init_project.py writes types in the order A, B, C, D, but nothing in the
    GSD format guarantees it, and a positional assumption fails silently with
    physically plausible numbers. Resolve by name and fail loudly instead.
    """
    g = []
    for t in type_names:
        if t in SMALL_TYPES:
            g.append(0)
        elif t in LARGE_TYPES:
            g.append(1)
        else:
            raise ValueError(f"unrecognised particle type {t!r}; "
                             f"expected {SMALL_TYPES + LARGE_TYPES}")
    return np.asarray(g, dtype=np.intp)


def radii_of_types(type_names, alpha, beta):
    """Radius per type, in the order the trajectory declares them."""
    R = species_radii(alpha, beta)
    table = dict(zip(("A", "B", "C", "D"), R))
    return np.asarray([table[t] for t in type_names], dtype=float)


def species_radii(alpha: float, beta: float, R0: float = R0_REF) -> np.ndarray:
    """Radii of species A, B, C, D. Same construction as init_project.py."""
    denom = alpha + (1.0 - alpha) * beta ** 3
    if denom <= 0:
        raise ValueError(f"invalid denominator for R_S: alpha={alpha}, beta={beta}")
    R_S = R0 / denom ** (1.0 / 3.0)
    return np.array([R_S, SQRT2 * R_S, beta * R_S, SQRT2 * beta * R_S], dtype=float)


def morse_U0(r0: np.ndarray, eps: float = EPSILON, kappa: float = KAPPA) -> np.ndarray:
    """U0 such that U_rep(0) = eps. expm1 keeps precision at small kappa*r0."""
    return eps / np.expm1(kappa * r0) ** 2


def pair_force_magnitude(r, r0, kappa=KAPPA, eps=EPSILON):
    """f(r) = -dU/dr for the truncated-shifted Morse repulsion. Zero for r >= r0."""
    U0 = morse_U0(r0, eps, kappa)
    e1 = np.exp(-kappa * (r - r0))
    f = 2.0 * kappa * U0 * (e1 * e1 - e1)
    return np.where(r < r0, f, 0.0)


# --------------------------------------------------------------------------
# Triclinic minimum image (required: Lees-Edwards tilts the box)
# --------------------------------------------------------------------------
def lattice_vectors(box):
    Lx, Ly, Lz, xy, xz, yz = (float(v) for v in box[:6])
    a1 = np.array([Lx, 0.0, 0.0])
    a2 = np.array([xy * Ly, Ly, 0.0])
    a3 = np.array([xz * Lz, yz * Lz, Lz])
    return a1, a2, a3


def _refine_images(vecs: np.ndarray, box) -> np.ndarray:
    """Shortest image by search over the 26 neighbouring cells."""
    a1, a2, a3 = lattice_vectors(box)
    best = vecs
    best_r2 = np.einsum("...k,...k->...", vecs, vecs)
    for n1 in (-1, 0, 1):
        for n2 in (-1, 0, 1):
            for n3 in (-1, 0, 1):
                if n1 == 0 and n2 == 0 and n3 == 0:
                    continue
                cand = vecs + (n1 * a1 + n2 * a2 + n3 * a3)
                r2 = np.einsum("...k,...k->...", cand, cand)
                m = r2 < best_r2
                if m.any():
                    best = np.where(m[..., None], cand, best)
                    best_r2 = np.where(m, r2, best_r2)
    return best


def minimum_image(dr: np.ndarray, box, refine: bool = True,
                  safe_r2: float | None = None) -> np.ndarray:
    """
    Minimum-image displacement in a HOOMD triclinic box
    box = (Lx, Ly, Lz, xy, xz, yz), lattice vectors
        a1 = (Lx, 0, 0), a2 = (xy*Ly, Ly, 0), a3 = (xz*Lz, yz*Lz, Lz).

    The xy tilt grows with accumulated strain under Lees-Edwards, so it must be
    read per frame. Ignoring it corrupts every pair separation in the box.

    Rounding fractional coordinates alone lands in the primitive cell but is not
    guaranteed to be the shortest image in a skewed cell, so a search over the
    26 neighbouring images follows. Pass safe_r2 = (d_min/2)^2 to restrict that
    search to vectors that could still be shortened, which is a large speedup
    and changes no result.
    """
    Lx, Ly, Lz, xy, xz, yz = (float(v) for v in box[:6])
    f3 = dr[..., 2] / Lz
    f2 = (dr[..., 1] - yz * Lz * f3) / Ly
    f1 = (dr[..., 0] - xy * Ly * f2 - xz * Lz * f3) / Lx

    f1 = f1 - np.round(f1)
    f2 = f2 - np.round(f2)
    f3 = f3 - np.round(f3)

    out = np.empty_like(dr)
    out[..., 0] = Lx * f1 + xy * Ly * f2 + xz * Lz * f3
    out[..., 1] = Ly * f2 + yz * Lz * f3
    out[..., 2] = Lz * f3

    if not refine:
        return out

    if safe_r2 is None:
        return _refine_images(out, box)

    # Vectors already inside the guaranteed-minimum radius need no search.
    r2 = np.einsum("...k,...k->...", out, out)
    far = r2 > safe_r2
    if far.any():
        out[far] = _refine_images(out[far], box)
    return out


def box_volume(box) -> float:
    return float(box[0]) * float(box[1]) * float(box[2])


def min_plane_spacing(box) -> float:
    """
    Smallest distance between opposite faces of the triclinic cell.

    A wrapped vector shorter than half this distance is guaranteed to be the
    minimum image. min(Lx, Ly, Lz) is NOT the right bound once the box tilts.
    """
    a1, a2, a3 = lattice_vectors(box)
    V = abs(float(np.dot(a1, np.cross(a2, a3))))
    return min(V / np.linalg.norm(np.cross(a2, a3)),
               V / np.linalg.norm(np.cross(a3, a1)),
               V / np.linalg.norm(np.cross(a1, a2)))


# --------------------------------------------------------------------------
# Core: partial stress of one configuration
# --------------------------------------------------------------------------
def frame_partial_stress(positions, typeid, radii_by_type, group_by_type,
                         box, chunk=256):
    """
    Return (sigma_tot, sigma_SS, sigma_SL, sigma_LL) for the xy component,
    and the contact counts per pair type.

    Chunked over i to keep memory flat for larger N.
    """
    N = positions.shape[0]
    d_min = min_plane_spacing(box)
    safe_r2 = (0.5 * d_min) ** 2

    r_of_particle = radii_by_type[typeid]
    grp = group_by_type[typeid]

    rc_max = 2.0 * float(np.max(radii_by_type))
    if rc_max > 0.5 * d_min:
        raise ValueError(
            f"cutoff {rc_max:.3f} exceeds half the smallest plane spacing "
            f"({0.5 * d_min:.3f}); single minimum image is not valid"
        )

    w = np.zeros(3, dtype=float)          # SS, SL, LL
    counts = np.zeros(3, dtype=np.int64)

    for start in range(0, N, chunk):
        stop = min(start + chunk, N)
        idx_i = np.arange(start, stop)

        dr = positions[idx_i, None, :] - positions[None, :, :]
        dr = minimum_image(dr, box, safe_r2=safe_r2)

        r2 = np.einsum("ijk,ijk->ij", dr, dr)
        r0 = r_of_particle[idx_i, None] + r_of_particle[None, :]

        # keep each unordered pair once: j > i
        jj = np.arange(N)[None, :]
        upper = jj > idx_i[:, None]
        close = (r2 < r0 * r0) & upper
        if not close.any():
            continue

        ii_sel, jj_sel = np.nonzero(close)
        r = np.sqrt(r2[ii_sel, jj_sel])
        r0_sel = r0[ii_sel, jj_sel]
        f = pair_force_magnitude(r, r0_sel)

        dx = dr[ii_sel, jj_sel, 0]
        dy = dr[ii_sel, jj_sel, 1]
        # r_ij,x * F_ij,y = f(r) * dx * dy / r
        contrib = f * dx * dy / r

        ptype = grp[idx_i[ii_sel]] + grp[jj_sel]   # 0 = SS, 1 = SL, 2 = LL

        w += np.bincount(ptype, weights=contrib, minlength=3)
        counts += np.bincount(ptype, minlength=3)

    V = box_volume(box)
    partials = w / V
    return partials.sum(), partials[0], partials[1], partials[2], counts


# --------------------------------------------------------------------------
# Trajectory handling
# --------------------------------------------------------------------------
def find_trajectory(job_dir, explicit=None):
    """Locate the production GSD, skipping the initial configuration."""
    if explicit:
        p = os.path.join(job_dir, explicit)
        return p if os.path.isfile(p) else None
    skip = {"initial.gsd", "restart.gsd"}
    cands = [
        p for p in sorted(glob.glob(os.path.join(job_dir, "*.gsd")))
        if os.path.basename(p) not in skip
    ]
    if not cands:
        return None
    # prefer the largest file, which is the trajectory rather than a snapshot
    return max(cands, key=os.path.getsize)


def analyse_trajectory(path, alpha, beta, discard_frac=0.5, stride=1,
                       max_frames=None, chunk=256):
    """Per-frame partial stresses over the steady-state window."""
    import gsd.hoomd

    with gsd.hoomd.open(path, "r") as traj:
        n_total = len(traj)
        if n_total == 0:
            return None
        start = int(discard_frac * n_total)
        sel = list(range(start, n_total, stride))
        if max_frames is not None and len(sel) > max_frames:
            step = math.ceil(len(sel) / max_frames)
            sel = sel[::step]

        type_names = list(traj[start].particles.types)
        radii_by_type = radii_of_types(type_names, alpha, beta)
        group_by_type = group_of_types(type_names)

        rows = []
        for k in sel:
            fr = traj[k]
            pos = np.asarray(fr.particles.position, dtype=float)
            tid = np.asarray(fr.particles.typeid, dtype=np.intp)
            box = np.asarray(fr.configuration.box, dtype=float)
            tot, ss, sl, ll, counts = frame_partial_stress(
                pos, tid, radii_by_type, group_by_type, box, chunk=chunk
            )
            rows.append((tot, ss, sl, ll, counts[0], counts[1], counts[2]))

    if not rows:
        return None
    return np.asarray(rows, dtype=float), n_total, len(rows)


def logged_global_sigma_xy(job_dir, discard_frac=0.5):
    """Mean signed pressure_tensor[:,1] over the same window, for validation."""
    import h5py

    path = os.path.join(job_dir, "stresslog.h5")
    if not os.path.isfile(path):
        return None
    try:
        with h5py.File(path, "r") as f:
            key = "hoomd-data/md/compute/ThermodynamicQuantities/pressure_tensor"
            data = np.asarray(f[key][:, 1], dtype=float)
    except (OSError, KeyError):
        return None
    if data.size == 0:
        return None
    tail = data[int(discard_frac * data.size):]
    tail = tail[np.isfinite(tail)]
    return float(tail.mean()) if tail.size else None


# --------------------------------------------------------------------------
# Self-test
# --------------------------------------------------------------------------
def selftest():
    ok = True

    # 1. potential normalisation: U_rep(0) = eps
    for r0 in (0.5, 1.0, 2.0, 2.5):
        U0 = morse_U0(np.array(r0))
        U_at_zero = U0 * (math.exp(2 * KAPPA * r0) - 2 * math.exp(KAPPA * r0) + 1.0)
        if abs(U_at_zero - EPSILON) > 1e-9:
            print(f"[FAIL] U_rep(0) = {U_at_zero} for r0 = {r0}")
            ok = False
    print("[ok] U_rep(0) = eps for all contact distances")

    # 2. force is minus the numerical derivative of the shifted potential
    r0 = 1.3
    U0 = morse_U0(np.array(r0))

    def U(r):
        e = math.exp(-KAPPA * (r - r0))
        return U0 * (e * e - 2 * e) + U0

    h = 1e-6
    for r in (0.6, 0.9, 1.1, 1.29):
        num = -(U(r + h) - U(r - h)) / (2 * h)
        ana = float(pair_force_magnitude(np.array(r), np.array(r0)))
        if abs(num - ana) > 1e-4 * max(1.0, abs(num)):
            print(f"[FAIL] force at r={r}: analytic {ana}, numerical {num}")
            ok = False
    print("[ok] f(r) matches -dU/dr")

    # 3. force is repulsive inside contact and zero outside
    if float(pair_force_magnitude(np.array(1.0), np.array(1.3))) <= 0:
        print("[FAIL] force is not repulsive inside contact")
        ok = False
    if float(pair_force_magnitude(np.array(1.4), np.array(1.3))) != 0.0:
        print("[FAIL] force is nonzero outside contact")
        ok = False
    print("[ok] force sign and truncation")

    # 4. minimum image in a tilted box, against brute-force image search
    rng = np.random.default_rng(0)
    box = (9.0, 9.0, 9.0, 0.37, 0.0, 0.0)
    Lx, Ly, Lz, xy, xz, yz = box
    a1 = np.array([Lx, 0.0, 0.0])
    a2 = np.array([xy * Ly, Ly, 0.0])
    a3 = np.array([xz * Lz, yz * Lz, Lz])
    max_err = 0.0
    for _ in range(200):
        dr = rng.uniform(-15, 15, size=3)
        mine = minimum_image(dr[None, :], box)[0]
        best = None
        for n1 in range(-2, 3):
            for n2 in range(-2, 3):
                for n3 in range(-2, 3):
                    cand = dr + n1 * a1 + n2 * a2 + n3 * a3
                    d = float(cand @ cand)
                    if best is None or d < best[0]:
                        best = (d, cand)
        max_err = max(max_err, float(np.abs(mine - best[1]).max()))
    if max_err > 1e-9:
        print(f"[FAIL] minimum image differs from brute force by {max_err:.2e}")
        ok = False
    else:
        print(f"[ok] triclinic minimum image (max error {max_err:.1e})")

    # 5. partial stresses sum to the total, and the SS/SL/LL split is exhaustive
    N = 200
    alpha, beta = 0.5, 1.6
    names = ["A", "B", "C", "D"]
    radii = radii_of_types(names, alpha, beta)
    groups = group_of_types(names)
    L = 6.0
    box = (L, L, L, 0.21, 0.0, 0.0)
    pos = rng.uniform(-L / 2, L / 2, size=(N, 3))
    tid = rng.integers(0, 4, size=N)
    tot, ss, sl, ll, counts = frame_partial_stress(pos, tid, radii, groups,
                                                   box, chunk=64)
    if abs(tot - (ss + sl + ll)) > 1e-12 * max(1.0, abs(tot)):
        print("[FAIL] partials do not sum to the total")
        ok = False
    tot2, *_ = frame_partial_stress(pos, tid, radii, groups, box, chunk=N)
    if abs(tot - tot2) > 1e-12 * max(1.0, abs(tot)):
        print("[FAIL] result depends on chunk size")
        ok = False
    print(f"[ok] additivity and chunk independence ({counts.sum()} contacts)")

    # 6. sigma_xy is invariant under global inversion (r -> -r keeps the lattice)
    tot_r, *_ = frame_partial_stress(-pos, tid, radii, groups, box, chunk=64)
    if abs(tot_r - tot) > 1e-9 * max(1.0, abs(tot)):
        print(f"[FAIL] inversion check: {tot:.6e} vs {tot_r:.6e}")
        ok = False
    else:
        print("[ok] sigma_xy invariant under inversion")

    # 7. sigma_xy changes sign under x -> -x (shear reversal)
    pos_m = pos.copy()
    pos_m[:, 0] *= -1
    box_m = (L, L, L, -0.21, 0.0, 0.0)
    tot_m, *_ = frame_partial_stress(pos_m, tid, radii, groups, box_m, chunk=64)
    if abs(tot_m + tot) > 1e-9 * max(1.0, abs(tot)):
        print(f"[FAIL] mirror check: {tot:.6e} vs {tot_m:.6e}")
        ok = False
    else:
        print("[ok] sigma_xy odd under x -> -x")

    # 8. results are invariant to the declared order of particle types
    perm = ["C", "A", "D", "B"]
    remap = {n: i for i, n in enumerate(perm)}
    tid_p = np.array([remap[names[t]] for t in tid], dtype=np.intp)
    tot_p, ss_p, sl_p, ll_p, _ = frame_partial_stress(
        pos, tid_p, radii_of_types(perm, alpha, beta), group_of_types(perm),
        box, chunk=64)
    if max(abs(tot_p - tot), abs(ss_p - ss), abs(sl_p - sl), abs(ll_p - ll)) \
            > 1e-12 * max(1.0, abs(tot)):
        print("[FAIL] result depends on the declared type order")
        ok = False
    else:
        print("[ok] invariant to type declaration order")

    # 9. restricted image search agrees with the full 26-image search
    box_t = (9.0, 9.0, 9.0, 0.49, 0.0, 0.0)
    d_half2 = (0.5 * min_plane_spacing(box_t)) ** 2
    v = rng.uniform(-20, 20, size=(4000, 3))
    full = minimum_image(v.copy(), box_t)
    fast = minimum_image(v.copy(), box_t, safe_r2=d_half2)
    if float(np.abs(full - fast).max()) > 1e-12:
        print("[FAIL] restricted image search differs from the full search")
        ok = False
    else:
        print("[ok] restricted image search matches the full search")

    print("\nself-test complete:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# --------------------------------------------------------------------------
# Driver over a signac project
# --------------------------------------------------------------------------
def sp_round(x, nd=3):
    return float(np.round(float(x), nd))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true",
                    help="run internal consistency checks and exit")
    ap.add_argument("--project", default=".")
    ap.add_argument("--phi", type=float, default=0.69)
    ap.add_argument("--Pe", type=float, default=10.0)
    ap.add_argument("--alpha", type=float, action="append", default=None,
                    help="restrict to these alpha values (repeatable)")
    ap.add_argument("--beta", type=float, action="append", default=None,
                    help="restrict to these beta values (repeatable)")
    ap.add_argument("--shear", type=float, action="append", default=None,
                    help="log10(gammadot) values to analyse, repeatable "
                         "(default: -6, i.e. gammadot = 1e-6 only)")
    ap.add_argument("--all-shear", action="store_true",
                    help="analyse every shear rate present instead of only 1e-6")
    ap.add_argument("--traj-name", default=None,
                    help="explicit GSD filename inside each job directory")
    ap.add_argument("--discard-frac", type=float, default=0.5,
                    help="leading fraction of frames treated as transient")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=200,
                    help="cap on frames used per replica")
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--outdir", default="data/partial_stress")
    ap.add_argument("--save-frames", action="store_true",
                    help="also write the per-frame partial time series")
    ap.add_argument("--frames-format", choices=("npz", "csv"), default="npz",
                    help="format for --save-frames output (default npz)")
    ap.add_argument("--validate", action="store_true",
                    help="compare the recomputed total against stresslog.h5")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()

    import signac

    os.makedirs(args.outdir, exist_ok=True)
    project = signac.get_project(args.project)

    want_alpha = {sp_round(a, 3) for a in args.alpha} if args.alpha else None
    want_beta = {sp_round(b, 3) for b in args.beta} if args.beta else None
    if args.all_shear:
        want_shear = None
    else:
        shears = args.shear if args.shear else [DEFAULT_SHEAR]
        want_shear = {sp_round(s, 3) for s in shears}
    print("shear rates: "
          + ("all present" if want_shear is None
             else ", ".join(f"{10.0 ** s:.0e}" for s in sorted(want_shear))))

    # (alpha, beta, gdot) -> list of per-replica summaries
    agg = defaultdict(list)
    validation = []

    for job in project:
        try:
            phi = sp_round(job.sp.phi, 2)
            pe = sp_round(job.sp.Pe, 3)
            shear = sp_round(job.sp.shear, 3)
            a = sp_round(job.sp.alpha, 3)
            b = sp_round(job.sp.beta, 3)
        except Exception:
            continue

        if phi != sp_round(args.phi, 2) or pe != sp_round(args.Pe, 3):
            continue
        if want_shear is not None and shear not in want_shear:
            continue
        if want_alpha is not None and a not in want_alpha:
            continue
        if want_beta is not None and b not in want_beta:
            continue

        traj = find_trajectory(job.path, args.traj_name)
        if traj is None:
            print(f"[skip] no trajectory GSD in {job.id}")
            continue

        try:
            out = analyse_trajectory(traj, a, b,
                                     discard_frac=args.discard_frac,
                                     stride=args.stride,
                                     max_frames=args.max_frames,
                                     chunk=args.chunk)
        except Exception as exc:
            print(f"[skip] {job.id}: {exc}")
            continue
        if out is None:
            print(f"[skip] {job.id}: no usable frames")
            continue

        rows, n_total, n_used = out
        gdot = 10.0 ** shear

        ss_mean = rows[:, 1].mean()
        sl_mean = rows[:, 2].mean()
        ll_mean = rows[:, 3].mean()
        summary = dict(
            tot=rows[:, 0].mean(),
            ss=ss_mean,
            sl=sl_mean,
            ll=ll_mean,
            s=ss_mean + 0.5 * sl_mean,
            l=ll_mean + 0.5 * sl_mean,
            tot_abs=np.abs(rows[:, 0]).mean(),
            n_ss=rows[:, 4].mean(),
            n_sl=rows[:, 5].mean(),
            n_ll=rows[:, 6].mean(),
            nframes=n_used,
        )
        agg[(a, b, gdot)].append(summary)

        if args.validate:
            logged = logged_global_sigma_xy(job.path, args.discard_frac)
            if logged is not None:
                validation.append((job.id, summary["tot"], logged))

        if args.save_frames:
            stem = (f"frames_phi_{phi:.2f}_Pe_{pe:.1f}_alpha_{a:.2f}"
                    f"_beta_{b:.3f}_gdot_{gdot:.1e}_idx_{int(job.sp.idx)}")
            if args.frames_format == "csv":
                np.savetxt(
                    os.path.join(args.outdir, stem + ".csv"), rows,
                    delimiter=",", fmt="%.9e",
                    header="sigma_tot,sigma_SS,sigma_SL,sigma_LL,n_SS,n_SL,n_LL",
                    comments="",
                )
            else:
                np.savez_compressed(
                    os.path.join(args.outdir, stem + ".npz"),
                    sigma_tot=rows[:, 0], sigma_SS=rows[:, 1],
                    sigma_SL=rows[:, 2], sigma_LL=rows[:, 3],
                    n_SS=rows[:, 4], n_SL=rows[:, 5], n_LL=rows[:, 6],
                )

        print(f"[done] alpha={a:.2f} beta={b:.3f} gdot={gdot:.1e} "
              f"idx={int(job.sp.idx)}  frames {n_used}/{n_total}  "
              f"sigma={summary['tot']:+.4e}  "
              f"S/L = {summary['s']:+.3e} {summary['l']:+.3e}  "
              f"SS/SL/LL = {summary['ss']:+.3e} {summary['sl']:+.3e} "
              f"{summary['ll']:+.3e}")

    if not agg:
        print("no data collected; check --project, --traj-name and the state points")
        return 1

    # ---- write one CSV per (alpha, beta) ---------------------------------
    import csv as _csv

    by_ab = defaultdict(list)
    for (a, b, gdot), reps in agg.items():
        by_ab[(a, b)].append((gdot, reps))

    def sem(v):
        v = np.asarray(v, dtype=float)
        return float(v.std(ddof=1) / math.sqrt(v.size)) if v.size > 1 else float("nan")

    for (a, b), entries in sorted(by_ab.items()):
        entries.sort(key=lambda e: e[0])
        fn = (f"partial_stress_phi_{args.phi:.2f}_Pe_{args.Pe:.1f}"
              f"_alpha_{a:.2f}_beta_{b:.3f}.csv")
        with open(os.path.join(args.outdir, fn), "w", newline="") as fh:
            w = _csv.writer(fh)
            w.writerow([
                "Shear Rate",
                "sigma_tot", "SEM tot",
                "sigma_S", "SEM S",
                "sigma_L", "SEM L",
                "sigma_SS", "SEM SS",
                "sigma_SL", "SEM SL",
                "sigma_LL", "SEM LL",
                "f_S", "f_L",
                "f_SS", "f_SL", "f_LL",
                "abs_mean_sigma", "mean_abs_sigma",
                "n_SS", "n_SL", "n_LL",
                "Nrep", "Nframes",
            ])
            for gdot, reps in entries:
                tot = [r["tot"] for r in reps]
                ss = [r["ss"] for r in reps]
                sl = [r["sl"] for r in reps]
                ll = [r["ll"] for r in reps]
                s = [r["s"] for r in reps]
                l = [r["l"] for r in reps]
                m_tot, m_ss, m_sl, m_ll = (float(np.mean(v)) for v in (tot, ss, sl, ll))
                m_s, m_l = float(np.mean(s)), float(np.mean(l))
                e_tot, e_ss, e_sl, e_ll = (sem(v) for v in (tot, ss, sl, ll))
                e_s, e_l = sem(s), sem(l)
                denom = abs(m_ss) + abs(m_sl) + abs(m_ll)
                frac = ([abs(m_ss) / denom, abs(m_sl) / denom, abs(m_ll) / denom]
                        if denom > 0 else [float("nan")] * 3)
                denom_sl = abs(m_s) + abs(m_l)
                frac_sl = ([abs(m_s) / denom_sl, abs(m_l) / denom_sl]
                         if denom_sl > 0 else [float("nan")] * 2)

                unresolved = [
                    lab for lab, m, e in
                    (("SS", m_ss, e_ss), ("SL", m_sl, e_sl), ("LL", m_ll, e_ll))
                    if np.isfinite(e) and abs(m) < e
                ]
                if unresolved:
                    print(f"[unresolved] alpha={a:.2f} beta={b:.3f} "
                          f"gdot={gdot:.1e}: {', '.join(unresolved)} consistent "
                          f"with zero across {len(reps)} replicas; the split is "
                          f"not converged even though the total is")

                w.writerow([
                    gdot,
                    m_tot, e_tot,
                    m_s, e_s,
                    m_l, e_l,
                    m_ss, e_ss,
                    m_sl, e_sl,
                    m_ll, e_ll,
                    frac_sl[0], frac_sl[1],
                    frac[0], frac[1], frac[2],
                    abs(m_tot),
                    float(np.mean([r["tot_abs"] for r in reps])),
                    float(np.mean([r["n_ss"] for r in reps])),
                    float(np.mean([r["n_sl"] for r in reps])),
                    float(np.mean([r["n_ll"] for r in reps])),
                    len(reps),
                    int(np.sum([r["nframes"] for r in reps])),
                ])
        print(f"wrote {fn}")

    if validation:
        rec = np.asarray([(c, l) for _, c, l in validation], dtype=float)
        num = np.abs(rec[:, 0] - rec[:, 1])
        den = np.maximum(np.abs(rec[:, 1]), 1e-30)
        rel = num / den
        print(f"\nvalidation against stresslog.h5 over {len(validation)} jobs:")
        print(f"  median relative difference {np.median(rel):.3e}, "
              f"worst {rel.max():.3e}")
        print("  a few percent is expected: the GSD frames and the HDF5 log are "
              "written on different periods, so the two averages sample "
              "different subsets of the same window.")

    print(
        "\nNote on signs. Partial stresses are additive only when signed, so the "
        "signed means are the primary columns. Two absolute conventions are "
        "written alongside: 'abs_mean_sigma' = |<sigma_xy>|, which matches "
        "shear_yield_stress.py, and 'mean_abs_sigma' = <|sigma_xy>|, which "
        "matches shear_stress_fluctuations.py and shear_stress_distributions.py. "
        "The second exceeds the first whenever fluctuations are comparable to "
        "the mean, which is the fluidised window; compare each existing figure "
        "against the column its own pipeline actually computed."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())