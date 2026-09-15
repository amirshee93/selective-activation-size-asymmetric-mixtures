#!/usr/bin/env python3
"""Two-panel yield-stress collapse for all-active Size_Ratio data.

Fits Herschel–Bulkley σ_Y from flow curves, then
    φ_J(β) = φ0 + c (ln β)^2
    σ_Y    = A (φ - φ_J)^Δ
and a variant with A(β) = A0 exp(-γ (ln β)^2).
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from scipy.optimize import curve_fit, least_squares

PHI_RE = re.compile(r"phi_([0-9.]+)_")
BETA_RE = re.compile(r"beta_([0-9.]+)\.csv$")


def herschel_bulkley(sr, sigma_Y, k, n):
    return sigma_Y + k * sr**n


def fit_yield_stress(sr, st, max_rel_error=0.25):
    sr = np.asarray(sr, float)
    st = np.asarray(st, float)
    mask = np.isfinite(sr) & np.isfinite(st) & (sr > 0)
    sr, st = sr[mask], st[mask]
    if sr.size < 4:
        return np.nan
    try:
        popt, pcov = curve_fit(
            herschel_bulkley,
            sr,
            st,
            p0=[1e-4, 1.0, 0.5],
            bounds=([0, 0, 0], [np.inf, np.inf, 1]),
            maxfev=20000,
        )
    except Exception:
        return np.nan
    sigma_Y = popt[0]
    err = np.sqrt(np.diag(pcov))[0]
    if sigma_Y > 0 and np.isfinite(err) and err / sigma_Y < max_rel_error:
        return float(sigma_Y)
    return np.nan


def load_flow_csv(path):
    with open(path) as fh:
        reader = csv.reader(fh)
        header = next(reader)
        if "shear_rate" in header:
            i_sr, i_st = header.index("shear_rate"), header.index("sigma_xy_mean")
        else:
            i_sr, i_st = header.index("gamma_dot"), header.index("shear_stress")
        sr, st = [], []
        for row in reader:
            if not row or row[0].startswith("#"):
                continue
            sr.append(float(row[i_sr]))
            st.append(float(row[i_st]))
    return np.array(sr), np.array(st)


def collect_yields(data_dir, min_sigma=5e-5):
    rows = []
    files = glob.glob(os.path.join(data_dir, "shear_stress_phi_*.csv"))
    if not files:
        raise FileNotFoundError(f"No shear_stress_phi_*.csv files in {data_dir}")
    for path in files:
        name = os.path.basename(path)
        mphi, mbeta = PHI_RE.search(name), BETA_RE.search(name)
        if not (mphi and mbeta):
            continue
        phi = float(mphi.group(1))
        beta = float(mbeta.group(1))
        sigma_Y = fit_yield_stress(*load_flow_csv(path))
        if np.isfinite(sigma_Y) and sigma_Y > min_sigma:
            rows.append((phi, beta, sigma_Y))
    if not rows:
        raise RuntimeError(f"No finite Herschel–Bulkley yields in {data_dir}")
    return np.array(rows).T


def r2_log(y, yhat):
    mask = np.isfinite(y) & np.isfinite(yhat) & (y > 0) & (yhat > 0)
    yt, yh = np.log(y[mask]), np.log(yhat[mask])
    return float(1.0 - np.sum((yt - yh) ** 2) / np.sum((yt - yt.mean()) ** 2))


def fit_models(phi, beta, sigma):
    def y_shift(params):
        phi0, c, A, delta = params
        x = phi - (phi0 + c * np.log(beta) ** 2)
        y = np.full_like(sigma, np.nan)
        ok = x > 0
        y[ok] = A * x[ok] ** delta
        return y

    def y_amp(params):
        phi0, c, A0, gamma, delta = params
        x = phi - (phi0 + c * np.log(beta) ** 2)
        amp = A0 * np.exp(-gamma * np.log(beta) ** 2)
        y = np.full_like(sigma, np.nan)
        ok = x > 0
        y[ok] = amp[ok] * x[ok] ** delta
        return y

    def resid(fun):
        def _resid(params):
            yhat = fun(params)
            r = np.empty(len(sigma))
            ok = np.isfinite(yhat) & (yhat > 0)
            r[ok] = np.log(sigma[ok]) - np.log(yhat[ok])
            r[~ok] = 4.0
            return r

        return _resid

    p_shift = least_squares(
        resid(y_shift),
        [0.685, 0.08, 0.05, 1.2],
        bounds=([0.62, 0.0, 1e-6, 0.3], [0.71, 1.2, 5, 4]),
        max_nfev=8000,
    ).x
    p_amp = least_squares(
        resid(y_amp),
        [0.685, 0.08, 0.08, 0.5, 1.2],
        bounds=([0.62, 0.0, 1e-6, -3, 0.3], [0.71, 1.2, 5, 8, 4]),
        max_nfev=10000,
    ).x
    return p_shift, p_amp, y_shift(p_shift), y_amp(p_amp)


def plot_collapse(phi, beta, sigma, p_shift, p_amp, y_shift, outfile):
    r2_shift = r2_log(sigma, y_shift)
    phi0, c, A, delta = p_shift
    phi0b, cb, A0, gamma, deltab = p_amp

    cmap = plt.cm.viridis
    norm = Normalize(vmin=np.log10(0.5), vmax=np.log10(2.0))

    def color_of(b):
        return cmap(norm(np.log10(b)))

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 11,
            "axes.labelsize": 13,
            "xtick.direction": "in",
            "ytick.direction": "in",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5), dpi=160, layout="constrained")

    ax = axes[0]
    x = phi - (phi0 + c * np.log(beta) ** 2)
    mask = (x > 0) & (sigma > 0) & np.isfinite(y_shift)
    for b in sorted(set(np.round(beta, 4))):
        mb = mask & np.isclose(beta, b, atol=0.011)
        if np.any(mb):
            ax.plot(x[mb], sigma[mb], "o", color=color_of(b), ms=5.5, alpha=0.88)
    xx = np.logspace(np.log10(max(x[mask].min(), 3e-4)), np.log10(x[mask].max()), 80)
    ax.plot(
        xx,
        A * xx**delta,
        "k-",
        lw=1.6,
        label=(
            r"$\sigma_Y = A(\phi-\phi_J)^{\Delta}$"
            + "\n"
            + fr"$A$={A:.3g}, $\Delta$={delta:.2f}"
        ),
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\phi-\phi_J(\beta)$")
    ax.set_ylabel(r"$\sigma_Y$")
    ax.set_title(fr"Working collapse   $R^2_{{\log}}={r2_shift:.2f}$")
    ax.legend(fontsize=8, frameon=False, loc="lower right")

    ax = axes[1]
    amp = A0 * np.exp(-gamma * np.log(beta) ** 2)
    x2 = phi - (phi0b + cb * np.log(beta) ** 2)
    mask = (x2 > 0) & (sigma > 0) & (amp > 0)
    yhat_amp = y_amp_values(p_amp, phi, beta, sigma)
    r2_amp = r2_log(sigma, yhat_amp)
    for b in sorted(set(np.round(beta, 4))):
        mb = mask & np.isclose(beta, b, atol=0.011)
        if np.any(mb):
            ax.plot(x2[mb], sigma[mb] / amp[mb], "o", color=color_of(b), ms=5.5, alpha=0.88)
    xx = np.logspace(np.log10(max(x2[mask].min(), 3e-4)), np.log10(x2[mask].max()), 80)
    ax.plot(
        xx,
        xx**deltab,
        "k-",
        lw=1.6,
        label=(
            r"$A(\beta)=A_0 e^{-\gamma(\ln\beta)^2}$"
            + "\n"
            + fr"$\Delta$={deltab:.2f}, $\gamma$={gamma:.2f}"
        ),
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\phi-\phi_J(\beta)$")
    ax.set_ylabel(r"$\sigma_Y / A(\beta)$")
    ax.set_title(fr"With $\beta$-dependent amplitude   $R^2_{{\log}}={r2_amp:.2f}$")
    ax.legend(fontsize=8, frameon=False, loc="lower right")

    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, pad=0.02, shrink=0.92)
    cbar.set_label(r"$\log_{10}\beta$")

    os.makedirs(os.path.dirname(outfile) or ".", exist_ok=True)
    fig.savefig(outfile)
    plt.close(fig)
    return r2_shift, r2_amp


def y_amp_values(params, phi, beta, sigma):
    phi0, c, A0, gamma, delta = params
    x = phi - (phi0 + c * np.log(beta) ** 2)
    amp = A0 * np.exp(-gamma * np.log(beta) ** 2)
    y = np.full_like(sigma, np.nan)
    ok = x > 0
    y[ok] = amp[ok] * x[ok] ** delta
    return y


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        default=os.path.join(here, "..", "Fixed_Pe", "shear_stress", "active", "data"),
        help="Directory with shear_stress_phi_*_beta_*.csv",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(
            here, "figures", "yield_stress", "yield_stress_scaling_collapse_active.png"
        ),
        help="Output PNG path",
    )
    args = parser.parse_args()

    phi, beta, sigma = collect_yields(args.data_dir)
    p_shift, p_amp, y_shift, _ = fit_models(phi, beta, sigma)
    r2_shift, r2_amp = plot_collapse(
        phi, beta, sigma, p_shift, p_amp, y_shift, args.output
    )

    print(f"n_yields = {len(sigma)}")
    print(
        "shift model: phi0={:.5f} c={:.5f} A={:.5g} Delta={:.3f} R2_log={:.3f}".format(
            *p_shift, r2_shift
        )
    )
    print(
        "amp model:   phi0={:.5f} c={:.5f} A0={:.5g} gamma={:.3f} Delta={:.3f} R2_log={:.3f}".format(
            *p_amp, r2_amp
        )
    )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
