"""Shared loaders for the curated SI figures (real simulation data only)."""
import os, re, glob, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
for _p in (HERE, os.path.join(REPO, "analysis")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import gen_r4 as G
import oldstyle as S  # applies publication rcParams on import
ROOT = os.path.join(REPO, "data")
FF = os.path.join(REPO, "data", "finite_size")
SUP = os.path.join(REPO, "data", "vacc_analysis", "cluster_data")
FLOOR = 5e-5
BS = [0.5, 0.54, 0.58, 0.62, 0.67, 0.72, 0.77, 0.83, 0.9, 0.96, 1.04, 1.12, 1.2, 1.29, 1.39, 1.49, 1.61, 1.73, 1.86, 2.0]
ALS = [round(0.1 * i, 1) for i in range(11)]

def flow(path):
    d = np.genfromtxt(path, delimiter=",", names=True)
    names = d.dtype.names
    g = d["shear_rate"] if "shear_rate" in names else d["gamma_dot"]
    s = d["sigma_xy_mean"] if "sigma_xy_mean" in names else d["shear_stress"]
    se = d["sigma_xy_sem"] if "sigma_xy_sem" in names else np.full(len(g), np.nan)
    o = np.argsort(g)
    return np.asarray(g[o], float), np.asarray(s[o], float), np.asarray(se[o], float)

def classify(g, s, tol=0.25, floor=0.0):
    sy, k, n, rel, ok = G.fit_hb(g, s)
    res = bool(ok and sy > 0 and np.isfinite(rel) and rel < tol and sy > floor)
    return res, sy, rel, k, n

def fixed_phi(a, b):
    return flow(os.path.join(ROOT, "Fixed_phi", "shear_stress", f"shear_stress_nr_{a:.2f}_beta_{b:.2f}.csv"))

def protocol(sub, phi, b):
    return flow(os.path.join(ROOT, "Fixed_Pe", "shear_stress", sub, "data", f"shear_stress_phi_{phi:.2f}_beta_{b:.2f}.csv"))

def low(g, s, se):
    i = int(np.argmin(np.abs(np.log10(g) + 6))); return s[i], se[i]

def pdi_phiL(a, b):
    return G.pdi_phiL(a, b)
