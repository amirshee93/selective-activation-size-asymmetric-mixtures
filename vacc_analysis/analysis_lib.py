"""Shared helpers for selective-activation analysis."""
from __future__ import annotations

import math

import numpy as np

R0 = 0.5
KAPPA = 0.01


def species_radii(alpha, beta, r0=R0):
    """Radii of A, B, C, D (and the equivalent random set1/set2 families)."""
    alpha = float(alpha)
    beta = float(beta)
    rA = r0 / (alpha + (1.0 - alpha) * beta**3) ** (1.0 / 3.0)
    rB = math.sqrt(2.0) * rA
    rC = beta * rA
    rD = math.sqrt(2.0) * rC
    return {"A": rA, "B": rB, "C": rC, "D": rD, "set1s": rA, "set1b": rB, "set2s": rC, "set2b": rD}


def morse_force(r, r0, kappa=KAPPA):
    """Repulsive Morse force magnitude (-dU/dr) used in the simulations."""
    u0 = 1.0 / (np.exp(2.0 * kappa * r0) - 2.0 * np.exp(kappa * r0) + 1.0)
    x = r - r0
    return u0 * (2.0 * kappa * np.exp(-2.0 * kappa * x) - 2.0 * kappa * np.exp(-kappa * x))


def particle_tables(frame, alpha, beta):
    """Return radii and boolean masks from a GSD frame.

    Selective protocol types: A,B active; C,D passive.
    Random protocol types: set{1,2}_{small,big}_{active,passive}.
    Large class is the geometrically larger *species* (set1 if beta<1, set2 if beta>1).
    """
    types = list(frame.particles.types)
    tid = np.asarray(frame.particles.typeid)
    names = np.array([types[int(t)] for t in tid])
    radmap = species_radii(alpha, beta)

    if set(types) <= {"A", "B", "C", "D"}:
        radii = np.array([radmap[n] for n in names])
        is_active = np.isin(names, ("A", "B"))
        is_set1 = is_active
    else:
        radii = np.empty(len(tid), dtype=float)
        for i, n in enumerate(names):
            if "set1" in n and "small" in n:
                radii[i] = radmap["set1s"]
            elif "set1" in n and "big" in n:
                radii[i] = radmap["set1b"]
            elif "set2" in n and "small" in n:
                radii[i] = radmap["set2s"]
            elif "set2" in n and "big" in n:
                radii[i] = radmap["set2b"]
            else:
                raise ValueError(f"unrecognized type name {n}")
        is_active = np.array(["active" in n for n in names])
        is_set1 = np.array(["set1" in n for n in names])

    beta = float(beta)
    if beta < 1.0:
        is_large = is_set1
    elif beta > 1.0:
        is_large = ~is_set1
    else:
        is_large = is_set1
    return radii, is_active, is_large, is_set1, names


def nonaffine_displacements(frames, gdot, dt):
    """Lees-Edwards nonaffine displacements relative to the first frame.

    Incremental wrap, then subtract the affine stream gdot * dt * y * e_x.
    """
    nfr = len(frames)
    n = frames[0].particles.N
    acc = np.zeros((n, 3), dtype=float)
    out = np.zeros((nfr, n, 3), dtype=float)
    pos_prev = np.asarray(frames[0].particles.position, dtype=float)
    step_prev = int(frames[0].configuration.step)
    try:
        from freud.box import Box
    except ImportError:
        Box = None
    for t in range(1, nfr):
        fr = frames[t]
        pos = np.asarray(fr.particles.position, dtype=float)
        step = int(fr.configuration.step)
        box_arr = np.asarray(fr.configuration.box, dtype=float)
        if Box is not None:
            box = Box.from_box(box_arr)
            dpos = np.asarray(box.wrap(pos - pos_prev), dtype=float)
        else:
            L = box_arr[:3]
            dpos = pos - pos_prev
            dpos -= L * np.round(dpos / L)
        dtau = (step - step_prev) * float(dt)
        dpos[:, 0] -= float(gdot) * dtau * pos_prev[:, 1]
        acc += dpos
        out[t] = acc
        pos_prev = pos
        step_prev = step
    return out


def latter_half(n):
    return max(n // 2, 0)
