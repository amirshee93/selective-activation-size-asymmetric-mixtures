#!/usr/bin/env python3
"""Herschel-Bulkley (sigma_Y, K, n) and low-shear viscosity from flow-curve CSVs.

The manuscript quotes enhanced viscosity and uses HB yield, but only sigma_Y
was saved. This reads replica-averaged flow curves (already |<P_xy>|) and
writes a full constitutive table. Failed fits are NaN, never a 1e-5 floor.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re

import numpy as np
from scipy.optimize import curve_fit

RE_PHI_BETA = re.compile(r"shear_stress_phi_([0-9.]+)_beta_([0-9.]+)\.csv$")
RE_NR_BETA = re.compile(r"shear_stress_nr_([0-9.]+)_beta_([0-9.]+)\.csv$")
RE_PHI_ALPHA = re.compile(r"shear_stress_phi_([0-9.]+)_alpha_([0-9.]+)\.csv$")


def hb(g, sy, k, n):
    return sy + k * np.power(g, n)


def load_curve(path):
    g, s, e = [], [], []
    with open(path) as fh:
        r = csv.DictReader(fh)
        fields = r.fieldnames or []
        gcol = "shear_rate" if "shear_rate" in fields else "Shear Rate"
        scol = "sigma_xy_mean" if "sigma_xy_mean" in fields else "Shear Stress"
        ecol = "sigma_xy_sem" if "sigma_xy_sem" in fields else ("Error" if "Error" in fields else None)
        for row in r:
            g.append(float(row[gcol]))
            s.append(float(row[scol]))
            e.append(float(row[ecol]) if ecol and row.get(ecol) not in (None, "") else np.nan)
    order = np.argsort(g)
    return np.asarray(g)[order], np.asarray(s)[order], np.asarray(e)[order]


def fit_hb(g, s):
    if len(g) < 3:
        return dict(sigma_Y=np.nan, K=np.nan, n=np.nan, rel_err=np.nan, ok=False)
    p0 = [max(float(s[0]), 1e-8), max(float(s[-1] - s[0]), 1e-8), 0.5]
    bounds = ([0.0, 0.0, 0.05], [max(2.0 * float(s.max()), 1e-6), np.inf, 1.0])
    try:
        popt, pcov = curve_fit(hb, g, s, p0=p0, bounds=bounds, maxfev=30000)
        sy, k, n = map(float, popt)
        err = float(np.sqrt(pcov[0, 0])) if np.isfinite(pcov[0, 0]) else np.nan
        rel = err / sy if sy > 0 and np.isfinite(err) else np.nan
        ok = bool(sy > 0 and np.isfinite(rel) and rel < 0.2)
        if not ok:
            sy = np.nan
        return dict(sigma_Y=sy, K=k, n=n, rel_err=rel, ok=ok)
    except Exception:
        return dict(sigma_Y=np.nan, K=np.nan, n=np.nan, rel_err=np.nan, ok=False)


def parse_name(path):
    base = os.path.basename(path)
    m = RE_PHI_BETA.search(base)
    if m:
        return dict(phi=float(m.group(1)), beta=float(m.group(2)), alpha=np.nan)
    m = RE_NR_BETA.search(base)
    if m:
        return dict(phi=np.nan, alpha=float(m.group(1)), beta=float(m.group(2)))
    m = RE_PHI_ALPHA.search(base)
    if m:
        return dict(phi=float(m.group(1)), alpha=float(m.group(2)), beta=np.nan)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(args.indir, "shear_stress_*.csv")))
    rows = []
    visc_rows = []
    for path in paths:
        meta = parse_name(path)
        if meta is None:
            continue
        g, s, e = load_curve(path)
        fit = fit_hb(g, s)
        row = dict(meta)
        row.update(fit)
        row["sigma_low"] = float(s[0]) if len(s) else np.nan
        row["eta_low"] = float(s[0] / g[0]) if len(s) and g[0] > 0 else np.nan
        rows.append(row)
        for gi, si, ei in zip(g, s, e):
            visc_rows.append(dict(meta, shear_rate=gi, sigma=si, sigma_sem=ei, eta=si / gi if gi else np.nan))

    out_y = os.path.join(args.outdir, "hb_full.csv")
    if rows:
        keys = list(rows[0].keys())
        with open(out_y, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {len(rows)} HB rows -> {out_y}")
    out_v = os.path.join(args.outdir, "viscosity.csv")
    if visc_rows:
        keys = list(visc_rows[0].keys())
        with open(out_v, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(visc_rows)
        print(f"wrote {len(visc_rows)} viscosity rows -> {out_v}")


if __name__ == "__main__":
    main()
