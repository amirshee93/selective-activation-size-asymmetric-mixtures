#!/usr/bin/env python3
"""Build the main, Extended Data, and Supplementary figure set from local CSVs."""
from __future__ import annotations

import csv
import glob
import os
import re
import shutil
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, FixedLocator, LogLocator, NullFormatter
from scipy.optimize import curve_fit, least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
ROOT = os.path.join(REPO, "data")
MAIN = os.path.join(REPO, "figures", "main")
SI = os.path.join(REPO, "figures", "supplementary")

FLOOR = 1e-6
MINY = 5e-5
FS, LS = 20, 16
PS = 50
LEG = dict(
    frameon=False,
    borderpad=-0.2,
    labelspacing=0.1,
    handletextpad=-0.1,
    columnspacing=0.2,
    fontsize=LS,
    title_fontsize=LS,
)

STYLE_MAP = {
    (0.1, 0.50): {"marker": "s", "color": "darkblue"},
    (0.1, 2.00): {"marker": "^", "color": "black"},
    (0.5, 0.50): {"marker": "o", "color": "darkred"},
    (0.5, 2.00): {"marker": "o", "color": "darkred"},
    (0.9, 0.50): {"marker": "^", "color": "black"},
    (0.9, 2.00): {"marker": "s", "color": "darkblue"},
}
BETA_STYLES = {
    0.50: {"marker": "^", "color": "C2"},
    0.54: {"marker": "s", "color": "C3"},
    0.96: {"marker": "o", "color": "C4"},
    1.04: {"marker": "o", "color": "C4"},
    1.86: {"marker": "s", "color": "C3"},
    2.00: {"marker": "^", "color": "C2"},
}
NR_STYLES = {
    0.1: {"marker": "o", "color": "navy"},
    0.3: {"marker": "s", "color": "darkorange"},
    0.5: {"marker": "D", "color": "darkgreen"},
    0.7: {"marker": "^", "color": "purple"},
    0.9: {"marker": "H", "color": "maroon"},
}
PHI_STYLES = {
    0.67: {"marker": "*", "color": "#264653"},
    0.68: {"marker": "o", "color": "#2a9d8f"},
    0.69: {"marker": "s", "color": "#e9c46a"},
    0.70: {"marker": "D", "color": "#f4a261"},
    0.71: {"marker": "^", "color": "#e76f51"},
    0.72: {"marker": "h", "color": "#6a4c93"},
}
MIXED_FLOW = [
    (0.50, "#03141B", "D"),
    (0.54, "#711334", "^"),
    (0.96, "#7c6322", "o"),
    (2.00, "#03141B", "D"),
    (1.86, "#711334", "^"),
    (1.04, "#7c6322", "o"),
]
SYS = [
    (r"$\mathrm{I}$", [(0.5, 0.50), (0.5, 2.00)], "darkred", "o"),
    (r"$\mathrm{II}$", [(0.1, 0.50), (0.9, 2.00)], "darkblue", "s"),
    (r"$\mathrm{III}$", [(0.1, 2.00), (0.9, 0.50)], "black", "^"),
]


def system_legend(ax, loc="upper left"):
    proxies, labs = [], []
    for name, pairs, color, mk in SYS:
        for a, b in pairs:
            openm = b < 1
            proxies.append(
                Line2D(
                    [0],
                    [0],
                    linestyle="None",
                    marker=mk,
                    markerfacecolor="none" if openm else color,
                    markeredgecolor=color,
                    markersize=8,
                )
            )
            labs.append(rf"${a:.1f},\,{b:.1f}$")
    ax.legend(proxies, labs, loc=loc, title=r"$\alpha=N_a/N,\ \beta=R_p/R_a$", ncol=2, **LEG)


def style(usetex=True):
    plt.rcParams["text.usetex"] = bool(usetex)
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Computer Modern Roman"]
    plt.rcParams["mathtext.fontset"] = "cm"
    plt.rcParams["xtick.direction"] = "in"
    plt.rcParams["ytick.direction"] = "in"
    if not usetex:
        plt.rcParams["font.sans-serif"] = ["Helvetica", "Arial", "DejaVu Sans"]
        plt.rcParams["mathtext.fontset"] = "dejavusans"


def save(fig, path_no_ext):
    fig.savefig(path_no_ext + ".png", dpi=600)
    plt.close(fig)
    print("wrote", path_no_ext + ".png")


def label(ax, s, dx=-0.15, dy=1.02):
    ax.text(dx, dy, rf"$\textbf{{{s}}}$", transform=ax.transAxes, fontsize=FS, fontweight="bold")


def ticks(ax):
    ax.tick_params(axis="both", which="both", labelsize=LS, direction="in")


def shade_beta(ax):
    ax.axvspan(0.48, 1.0, color="#f2d7d5", alpha=0.45, lw=0, zorder=0)
    ax.axvline(1.0, color="0.45", linewidth=0.9, linestyle=":", zorder=1)


def edges_lin(x):
    x = np.asarray(x, float)
    e = np.empty(len(x) + 1)
    e[1:-1] = 0.5 * (x[1:] + x[:-1])
    e[0] = x[0] - 0.5 * (x[1] - x[0])
    e[-1] = x[-1] + 0.5 * (x[-1] - x[-2])
    return e


def edges_log(x):
    x = np.asarray(x, float)
    lx = np.log(x)
    e = np.empty(len(x) + 1)
    e[1:-1] = np.exp(0.5 * (lx[1:] + lx[:-1]))
    e[0] = np.exp(lx[0] - 0.5 * (lx[1] - lx[0]))
    e[-1] = np.exp(lx[-1] + 0.5 * (lx[-1] - lx[-2]))
    return e


def beta_axis(ax, which="x"):
    ticks_b = np.arange(0.5, 2.01, 0.1)
    labels = [
        rf"${x:.1f}$" if any(np.isclose(x, p, atol=1e-6) for p in (0.5, 1.0, 2.0)) else ""
        for x in ticks_b
    ]
    if which == "x":
        ax.set_xscale("log")
        ax.set_xticks(ticks_b)
        ax.set_xticklabels(labels, fontsize=LS)
        ax.tick_params(axis="x", which="both", direction="in", length=4, labelsize=LS)
    else:
        ax.set_yscale("log")
        ax.set_yticks(ticks_b)
        ax.set_yticklabels(labels, fontsize=LS)
        ax.tick_params(axis="y", which="both", direction="in", length=4, labelsize=LS)


def alpha_axis(ax):
    major = np.arange(0.1, 1.0, 0.2)
    ax.set_xticks(major)
    ax.set_xticklabels([rf"${x:.1f}$" for x in major], fontsize=LS)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))


def newfig(figsize=(12, 7), right=0.98):
    fig = plt.figure(figsize=figsize)
    axes = [plt.subplot2grid((2, 3), (i, j)) for i in range(2) for j in range(3)]
    fig.subplots_adjust(left=0.075, right=right, bottom=0.08, top=0.95, wspace=0.35, hspace=0.35)
    return fig, axes


def pdf_axes(ax, ymax=1e5):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-5, 2.5e-3)
    ax.set_ylim(8e1, ymax)
    ax.set_xlabel(r"$|\sigma_{xy}|$", fontsize=FS, labelpad=-5)
    ax.set_ylabel(r"$\mathrm{PDF}(\dot\gamma=10^{-6})$", fontsize=FS)
    ax.tick_params(labelsize=LS)
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=range(1, 10), numticks=12))
    ax.tick_params(axis="x", which="minor", direction="in", length=2)


def flow_axes(ax, xmin=5e-7, xmax=1.5e-2, ymin=8e-5, ymax=1e-2):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel(r"$\dot\gamma$", fontsize=FS + 2, labelpad=-2)
    ax.set_ylabel(r"$\langle\sigma_{xy}\rangle$", fontsize=FS + 2)
    ax.tick_params(axis="both", labelsize=LS, direction="in", which="both")
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=range(1, 10), numticks=12))
    ax.tick_params(axis="x", which="minor", direction="in", length=2)


def drop_lines(ax, xs, ys, color, y_min=1e-5):
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    ok = np.isfinite(ys) & (ys > 0)
    xv, yv = xs[ok], ys[ok]
    if xv.size == 0:
        return
    if xv[0] > xs[0]:
        ax.vlines(xv[0], y_min, yv[0], linestyles="--", colors=color, linewidth=1.0, alpha=0.8)
    if xv[-1] < xs[-1]:
        ax.vlines(xv[-1], y_min, yv[-1], linestyles="--", colors=color, linewidth=1.0, alpha=0.8)


def overlay_hb(ax, sr, st, color, ls, max_rel=0.25):
    sy, k, n, rel, ok = fit_hb(sr, st)
    if not ok or not np.isfinite(rel) or rel >= max_rel:
        return
    srf = np.logspace(np.log10(np.asarray(sr).min()), np.log10(np.asarray(sr).max()), 150)
    ax.loglog(srf, hb(srf, sy, k, n), linestyle=ls, color=color, linewidth=1.2, alpha=0.9)


def hb(sr, sy, k, n):
    return sy + k * sr**n


def fit_hb(sr, st):
    sr, st = np.asarray(sr, float), np.asarray(st, float)
    m = np.isfinite(sr) & np.isfinite(st) & (sr > 0)
    sr, st = sr[m], st[m]
    if sr.size < 4:
        return np.nan, np.nan, np.nan, np.nan, False
    try:
        popt, pcov = curve_fit(
            hb, sr, st, p0=[1e-4, 1.0, 0.5], bounds=([0, 0, 0], [np.inf, np.inf, 1]), maxfev=20000
        )
        sy, k, n = popt
        err = float(np.sqrt(np.diag(pcov))[0])
        rel = err / sy if sy > 0 else np.inf
        return float(sy), float(k), float(n), float(rel), True
    except Exception:
        return np.nan, np.nan, np.nan, np.nan, False


def fit_yield(sr, st, max_rel=0.25):
    sy, _, _, rel, ok = fit_hb(sr, st)
    if ok and sy > 0 and np.isfinite(rel) and rel < max_rel:
        return sy
    return np.nan


def load_flow(path):
    with open(path) as fh:
        r = csv.reader(fh)
        h = next(r)
        i_sr = h.index("shear_rate") if "shear_rate" in h else h.index("gamma_dot")
        i_st = h.index("sigma_xy_mean") if "sigma_xy_mean" in h else h.index("shear_stress")
        sr, st = [], []
        for row in r:
            if not row or row[0].startswith("#"):
                continue
            sr.append(float(row[i_sr]))
            st.append(float(row[i_st]))
    return np.array(sr), np.array(st)


def sigma_low(sr, st, target=1e-6):
    sr, st = np.asarray(sr, float), np.asarray(st, float)
    i = int(np.argmin(np.abs(np.log10(sr) - np.log10(target))))
    return float(st[i])


def load_pdf(path):
    d = np.genfromtxt(path, delimiter=",", names=True)
    x, y = np.asarray(d["sigma_xy"], float), np.asarray(d["pdf"], float)
    m = np.isfinite(x) & np.isfinite(y) & (y > 0)
    x, y = x[m], y[m]
    if x.size and np.nanmin(x) < 0:
        xmax = float(np.nanmax(np.abs(x)))
        lo = max(xmax * 1e-4, 1e-8)
        s = np.logspace(np.log10(lo), np.log10(xmax), 2000)
        p = np.interp(s, x, y, left=0.0, right=0.0) + np.interp(-s, x, y, left=0.0, right=0.0)
        return s, p
    m = x > 0
    return x[m], y[m]


def pdi_phiL(alpha, beta):
    ra = 1.0 / (alpha + (1.0 - alpha) * beta**3) ** (1.0 / 3.0)
    radii = np.array([ra, np.sqrt(2) * ra, beta * ra, np.sqrt(2) * beta * ra])
    frac = np.array([alpha / 2, alpha / 2, (1 - alpha) / 2, (1 - alpha) / 2])
    m1 = float(np.dot(frac, radii))
    pdi = float(np.dot(frac, radii**2)) / m1**2
    phi_a = alpha / (alpha + (1 - alpha) * beta**3)
    phi_L = phi_a if beta < 1 else 1 - phi_a
    return pdi, phi_L, phi_a, beta < 1


def pair_map(betas):
    betas = np.array(sorted(set(betas)))
    return {float(b): float(betas[int(np.argmin(np.abs(betas - 1.0 / b)))]) for b in betas}


def collect_fixed_phi():
    rows = []
    rx = re.compile(r"shear_stress_nr_([0-9.]+)_beta_([0-9.]+)\.csv$")
    for path in glob.glob(os.path.join(ROOT, "Fixed_phi", "shear_stress", "shear_stress_nr_*.csv")):
        m = rx.search(os.path.basename(path))
        if not m:
            continue
        a, b = float(m.group(1)), float(m.group(2))
        sr, st = load_flow(path)
        pdi, phi_L, phi_a, large_act = pdi_phiL(a, b)
        sy = fit_yield(sr, st)
        rows.append(
            dict(
                alpha=a,
                beta=b,
                sr=sr,
                st=st,
                sigma_Y=sy if np.isfinite(sy) else FLOOR,
                sigma_Y_raw=sy,
                sigma_low=sigma_low(sr, st),
                pdi=pdi,
                phi_L=phi_L,
                phi_a=phi_a,
                large_is_active=large_act,
            )
        )
    return rows


def collect_protocol(subdir):
    rx = re.compile(r"shear_stress_phi_([0-9.]+)_beta_([0-9.]+)\.csv$")
    rows = []
    for path in glob.glob(os.path.join(ROOT, "Fixed_Pe", "shear_stress", subdir, "data", "shear_stress_phi_*.csv")):
        m = rx.search(os.path.basename(path))
        if not m:
            continue
        phi, b = float(m.group(1)), float(m.group(2))
        sr, st = load_flow(path)
        sy = fit_yield(sr, st)
        rows.append(dict(phi=phi, beta=b, sr=sr, st=st, sigma_Y=sy, sigma_low=sigma_low(sr, st)))
    return rows


def grid(rows, key):
    als = sorted({r["alpha"] for r in rows})
    bs = sorted({r["beta"] for r in rows})
    lu = {(r["alpha"], r["beta"]): r[key] for r in rows}
    Z = np.full((len(bs), len(als)), np.nan)
    for j, b in enumerate(bs):
        for i, a in enumerate(als):
            Z[j, i] = lu.get((a, b), np.nan)
    return np.array(als), np.array(bs), Z


def abs_pdf_moments(path):
    """Skewness and excess kurtosis of |σ| from a (possibly signed) KDE CSV."""
    d = np.genfromtxt(path, delimiter=",", names=True)
    x, y = np.asarray(d["sigma_xy"], float), np.asarray(d["pdf"], float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 8:
        return np.nan, np.nan
    s = np.linspace(0.0, float(np.nanmax(np.abs(x))), 4000)
    p = np.interp(s, x, y, left=0.0, right=0.0) + np.interp(-s, x, y, left=0.0, right=0.0)
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    mass = trap(p, s)
    if not np.isfinite(mass) or mass <= 0:
        return np.nan, np.nan
    w = p / mass
    mu = trap(s * w, s)
    c2 = trap((s - mu) ** 2 * w, s)
    if not np.isfinite(c2) or c2 <= 0:
        return np.nan, np.nan
    c3 = trap((s - mu) ** 3 * w, s)
    c4 = trap((s - mu) ** 4 * w, s)
    return float(c3 / c2**1.5), float(c4 / c2**2 - 3.0)


def collect_abs_moments(sr_tag="1.0e-06"):
    pdf_dir = os.path.join(ROOT, "Fixed_phi", "shear_stress_pdfs")
    skew, kurt = {}, {}
    for path in glob.glob(os.path.join(pdf_dir, f"phi_nr_*_sr_{sr_tag}.csv")):
        m = re.search(r"nr_([0-9.]+)_size_([0-9.]+)_sr", os.path.basename(path))
        if not m:
            continue
        a, b = float(m.group(1)), float(m.group(2))
        sk, ku = abs_pdf_moments(path)
        skew[(a, b)] = sk
        kurt[(a, b)] = ku
    return skew, kurt


def collect_skew():
    return collect_abs_moments()[0]


def collect_skew_phi(subdir="active_passive", sr_tag="1.0e-06"):
    """Same S_sigma skewness diagnostic as collect_skew(), on the (phi, beta) grid."""
    pdf_dir = os.path.join(ROOT, "Fixed_Pe", "shear_stress_pdfs", subdir, "data")
    skew = {}
    for path in glob.glob(os.path.join(pdf_dir, f"phi_*_size_*_sr_{sr_tag}.csv")):
        m = re.search(r"phi_([0-9.]+)_size_([0-9.]+)_sr", os.path.basename(path))
        if not m:
            continue
        phi, b = float(m.group(1)), float(m.group(2))
        sk, _ = abs_pdf_moments(path)
        skew[(round(phi, 3), round(b, 3))] = sk
    return skew


def nearest(rows, a, b):
    return min(rows, key=lambda r: abs(r["alpha"] - a) + abs(r["beta"] - b))


# ---------------------------------------------------------------------------
# Fig. 1
# ---------------------------------------------------------------------------
def fig1():
    src_dir = os.path.join(
        ROOT,
        "Selective activation drives steady shear rheology in size-asymmetric mixtures",
    )
    src = os.path.join(src_dir, "fig1.png")
    dst = os.path.join(MAIN, "fig1.png")
    if os.path.isfile(src):
        shutil.copy(src, dst)
        print("wrote", dst)

    def RA(alpha, beta, R0=0.5):
        return R0 / (alpha + (1 - alpha) * beta**3) ** (1 / 3)

    def pdi(alpha, beta):
        ra = RA(alpha, beta)
        radii = np.array([ra, ra * np.sqrt(2), beta * ra, beta * ra * np.sqrt(2)])
        f = np.array([alpha / 2, alpha / 2, (1 - alpha) / 2, (1 - alpha) / 2])
        return np.dot(f, radii**2) / np.dot(f, radii) ** 2

    als = np.linspace(0.025, 0.975, 401)
    bs = np.logspace(np.log10(0.45), np.log10(2.2), 401)
    P = np.zeros((len(bs), len(als)))
    for i, b in enumerate(bs):
        for j, a in enumerate(als):
            P[i, j] = pdi(a, b)

    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    fig.subplots_adjust(left=0.16, right=0.88, bottom=0.14, top=0.96)
    cf = ax.contourf(als, bs, P, levels=24, cmap="YlOrRd")
    pdi_i = pdi(0.5, 0.5)
    ax.contour(als, bs, P, levels=[pdi_i], colors="0.25", linewidths=1.0, linestyles="--")
    ax.set_yscale("log")
    beta_axis(ax, "y")
    swaps = [
        ((0.5, 0.5), (0.5, 2.0), "#1b4f72", 0.0),
        ((0.1, 0.5), (0.9, 2.0), "#922b21", 0.12),
        ((0.1, 2.0), (0.9, 0.5), "#196f3d", -0.12),
    ]
    for (a0, b0), (a1, b1), c, rad in swaps:
        ax.annotate(
            "",
            xy=(a1, b1),
            xytext=(a0, b0),
            arrowprops=dict(arrowstyle="<->", color=c, lw=1.3, connectionstyle=f"arc3,rad={rad}"),
            zorder=4,
        )
    for name, pairs, color, mk in SYS:
        for a, b in pairs:
            face = "none" if b < 1 else color
            ax.plot(a, b, marker=mk, ms=10, markerfacecolor=face, markeredgecolor=color, markeredgewidth=1.4, zorder=5)
            dx, dy = (8, 8) if b > 1 else (8, -14)
            ax.annotate(name, (a, b), textcoords="offset points", xytext=(dx, dy), fontsize=LS, color=color)
    ax.set_xlabel(r"$\alpha=N_a/N$", fontsize=FS)
    ax.set_ylabel(r"$\beta=R_p/R_a$", fontsize=FS)
    ax.set_xlim(0.04, 0.96)
    ticks(ax)
    alpha_axis(ax)
    cb = fig.colorbar(cf, ax=ax, pad=0.03, shrink=0.85)
    cb.set_label(r"$\mathrm{PDI}$", fontsize=FS)
    cb.ax.tick_params(labelsize=LS)
    ax.text(0.50, 0.78, r"PDI-preserving swap", transform=ax.transAxes, ha="center", fontsize=LS, color="0.25")
    save(fig, os.path.join(MAIN, "fig1_pdi"))


# ---------------------------------------------------------------------------
# Fig. 2
# ---------------------------------------------------------------------------
def fig2(rows):
    fig, (axa, axb, axc, axd, axe, axf) = newfig()
    fig.subplots_adjust(wspace=0.48, right=0.93)
    pdf_dir = os.path.join(ROOT, "Fixed_phi", "shear_stress_pdfs")
    data_skew = collect_skew()

    for name, pairs, color, mk in SYS:
        for a, b in pairs:
            fn = os.path.join(pdf_dir, f"phi_nr_{a:.2f}_size_{b:0>4.2f}_sr_1.0e-06.csv")
            if not os.path.isfile(fn):
                continue
            x, y = load_pdf(fn)
            openm = b < 1
            axa.loglog(x, y, linestyle="--" if openm else "-", color=color, linewidth=1, alpha=0.8)
            axa.loglog(
                x,
                y,
                linestyle="None",
                marker=mk,
                markevery=50,
                markerfacecolor="none" if openm else color,
                markeredgecolor=color,
                markersize=6,
                alpha=0.8,
            )
            r = nearest(rows, a, b)
            axb.loglog(
                r["sr"],
                r["st"],
                marker=mk,
                linestyle="None",
                markeredgecolor=color,
                markerfacecolor="none" if openm else color,
                markersize=6,
                alpha=0.9,
            )
            overlay_hb(axb, r["sr"], r["st"], color, "--" if openm else "-")
    pdf_axes(axa)
    label(axa, "a", dy=1.05)
    system_legend(axa)
    flow_axes(axb, ymin=1e-4, ymax=3e-2)
    label(axb, "b")
    system_legend(axb)

    als = sorted({r["alpha"] for r in rows})
    bs = sorted({r["beta"] for r in rows})
    luY = {(r["alpha"], r["beta"]): r["sigma_Y_raw"] for r in rows}
    for a, sty in NR_STYLES.items():
        ys = np.array([luY.get((a, b), np.nan) for b in bs], float)
        axc.scatter(
            bs,
            ys,
            marker=sty["marker"],
            edgecolors="black",
            facecolors=sty["color"],
            s=PS,
            linewidths=1.05,
            alpha=0.95,
            label=rf"${a:.1f}$",
            zorder=3,
        )
        axc.plot(bs, ys, linestyle="-", color=sty["color"], linewidth=1.0, alpha=0.9)
        drop_lines(axc, bs, ys, sty["color"])
    axc.set_xlim(0.48, 2.1)
    axc.set_ylim(1e-5, 1.5e-3)
    axc.set_yscale("log")
    axc.set_xlabel(r"$\beta=R_p/R_a$", fontsize=FS, labelpad=-2)
    axc.set_ylabel(r"$\sigma_Y$", fontsize=FS)
    axc.legend(title=r"$\alpha=N_a/N$", loc="lower left", ncol=1, **LEG)
    beta_axis(axc, "x")
    ticks(axc)
    label(axc, "c", dx=-0.2)

    for b, sty in BETA_STYLES.items():
        xs, ys = [], []
        for a in als:
            if 0.1 - 1e-9 <= a <= 0.9 + 1e-9:
                xs.append(a)
                ys.append(luY.get((a, b), np.nan))
        openm = b < 1
        axd.scatter(
            xs,
            ys,
            marker=sty["marker"],
            edgecolors=sty["color"],
            facecolors="none" if openm else sty["color"],
            s=PS,
            linewidths=1.15,
            alpha=0.95,
            label=rf"${b:.2f}$",
            zorder=3,
        )
        axd.plot(xs, ys, linestyle="--" if openm else "-", color=sty["color"], linewidth=1.0, alpha=0.9)
        drop_lines(axd, xs, ys, sty["color"])
    axd.set_yscale("log")
    axd.set_xlim(0.05, 0.95)
    axd.set_ylim(1e-5, 1.5e-3)
    axd.set_xlabel(r"$\alpha=N_a/N$", fontsize=FS + 2, labelpad=-2)
    axd.set_ylabel(r"$\sigma_Y$", fontsize=FS + 2)
    axd.legend(title=r"$\beta=R_p/R_a$", loc="lower right", ncol=2, **LEG)
    axd.yaxis.set_minor_locator(LogLocator(base=10.0, subs="auto", numticks=10))
    ticks(axd)
    alpha_axis(axd)
    label(axd, "d")

    als_g, bs_g, Y = grid(rows, "sigma_Y_raw")
    mask = (als_g >= 0.1) & (als_g <= 0.9)
    als_p, Yp = als_g[mask], Y[:, mask]
    Ym = np.ma.masked_where(~np.isfinite(Yp) | (Yp <= 0), Yp)
    cmap = plt.cm.magma_r.copy()
    cmap.set_bad("white")
    valid = Yp[np.isfinite(Yp) & (Yp > 0)]
    vmin, vmax = (valid.min(), valid.max()) if valid.size else (1e-6, 1e-3)
    axe.set_box_aspect(1)
    im = axe.pcolormesh(
        edges_lin(als_p),
        edges_log(bs_g),
        Ym,
        cmap=cmap,
        norm=LogNorm(vmin=vmin, vmax=vmax),
        shading="flat",
    )
    skew = np.full_like(Yp, np.nan)
    for j, b in enumerate(bs_g):
        for i, a in enumerate(als_p):
            skew[j, i] = data_skew.get((float(np.round(a, 2)), float(np.round(b, 2))), np.nan)
            if not np.isfinite(skew[j, i]):
                skew[j, i] = data_skew.get((a, b), np.nan)
    AA, BB = np.meshgrid(als_p, bs_g)
    axe.contour(AA, BB, skew, levels=[0.5], colors="k", linestyles="--", linewidths=1.4)
    axe.text(0.62, 1.80, r"$\textbf{Fluid}$", fontsize=LS, ha="center", va="center", color="k")
    axe.text(0.50, 0.90, r"$\textbf{Glass}$", fontsize=LS, ha="center", va="center", color="w")
    axe.set_xlabel(r"$\alpha=N_a/N$", fontsize=FS + 2)
    axe.set_ylabel(r"$\beta=R_p/R_a$", fontsize=FS + 2)
    beta_axis(axe, "y")
    ticks(axe)
    alpha_axis(axe)
    label(axe, "e", dx=-0.2)
    axe.set_title(r"$\sigma_Y$", fontsize=FS + 2)
    cb = fig.colorbar(im, ax=axe, pad=0.02, shrink=0.8)
    cb.ax.tick_params(labelsize=LS)

    # Partial stresses at γ̇=10^{-6} from the Fig. 2 trajectories.
    # sigma_a and sigma_p are the virials of types A,B (motile) and C,D (passive).
    # The map is (|σ_p|-|σ_a|)/(|σ_p|+|σ_a|). Cells whose total is smaller
    # than twice its replica uncertainty are left blank.
    partial_dir = os.path.join(ROOT, "Fixed_phi", "partial_stress")
    pat = re.compile(r"alpha_(\d+\.\d+)_beta_(\d+\.\d+)")
    partial = {}
    for fn in glob.glob(os.path.join(partial_dir, "partial_stress_*.csv")):
        m = pat.search(os.path.basename(fn))
        if not m:
            continue
        a, b = float(m.group(1)), float(m.group(2))
        if not (0.1 - 1e-9 <= a <= 0.9 + 1e-9):
            continue
        tab = np.atleast_1d(np.genfromtxt(fn, delimiter=",", names=True))
        g = np.array([float(r["Shear_Rate"]) for r in tab], float)
        i = int(np.argmin(np.abs(np.log10(g) - np.log10(1e-6))))
        rec = tab[i]
        sig_a = abs(float(rec["sigma_a"]))
        sig_p = abs(float(rec["sigma_p"]))
        denom = sig_a + sig_p
        sem_tot = float(rec["SEM_tot"])
        if denom <= 0 or abs(float(rec["sigma_tot"])) < 2.0 * sem_tot:
            partial[(a, b)] = np.nan
        else:
            partial[(a, b)] = (sig_p - sig_a) / denom
    als_f = np.array(sorted({a for a, _ in partial}))
    bs_f = np.array(sorted({b for _, b in partial}))
    Z = np.full((len(bs_f), len(als_f)), np.nan)
    for j, b in enumerate(bs_f):
        for i, a in enumerate(als_f):
            Z[j, i] = partial.get((float(a), float(b)), np.nan)
    axf.set_box_aspect(1)
    cmap = plt.cm.RdBu_r.copy()
    # Distinct from the white of A=0 on this diverging scale.
    cmap.set_bad("#6b705c")
    im2 = axf.pcolormesh(
        edges_lin(als_f),
        edges_log(bs_f),
        np.ma.masked_invalid(Z),
        cmap=cmap,
        norm=TwoSlopeNorm(0.0, vmin=-1.0, vmax=1.0),
        shading="flat",
    )
    if np.nanmin(Z) < 0.0 < np.nanmax(Z):
        axf.contour(als_f, bs_f, Z, levels=[0.0], colors="k", linestyles="--", linewidths=1.2)
    axf.set_xlabel(r"$\alpha=N_a/N$", fontsize=FS + 2)
    axf.set_ylabel(r"$\beta=R_p/R_a$", fontsize=FS + 2)
    beta_axis(axf, "y")
    ticks(axf)
    alpha_axis(axf)
    label(axf, "f", dx=-0.2)
    axf.set_title(r"$\mathcal{A}$", fontsize=FS + 2)
    cb2 = fig.colorbar(im2, ax=axf, pad=0.02, shrink=0.8)
    cb2.set_ticks([-1, 0, 1])
    cb2.ax.tick_params(labelsize=LS)
    save(fig, os.path.join(MAIN, "fig2"))


# ---------------------------------------------------------------------------
# Fig. 3
# ---------------------------------------------------------------------------
def fig3(sel, rnd):
    beta_show = 0.50
    pdf_s = os.path.join(ROOT, "Fixed_Pe", "shear_stress_pdfs", "active_passive", "data")
    pdf_r = os.path.join(ROOT, "Fixed_Pe", "shear_stress_pdfs", "random_activation", "data")
    # Color is the protocol. Marker, fill, and line style are the density.
    # Crimson is selective only, so panel c does not reuse it.
    sel_color, rnd_color = "crimson", "black"
    dens = (
        (0.69, "D", "-"),
        (0.68, "s", "--"),
    )

    fig = plt.figure(figsize=(12, 3.85))
    axa = plt.subplot2grid((1, 3), (0, 0))
    axb = plt.subplot2grid((1, 3), (0, 1))
    axc = plt.subplot2grid((1, 3), (0, 2))
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.20, top=0.90, wspace=0.34)

    proxy_a, labs_a = [], []
    for phi, mk, ls in dens:
        for folder, color, fill, name in (
            (pdf_s, sel_color, True, r"selective"),
            (pdf_r, rnd_color, False, r"random"),
        ):
            fn = os.path.join(folder, f"phi_{phi:.2f}_size_{beta_show:.2f}_sr_1.0e-06.csv")
            if not os.path.isfile(fn):
                continue
            x, y = load_pdf(fn)
            face = color if fill else "none"
            axa.loglog(
                x,
                y,
                color=color,
                linestyle=ls,
                marker=mk,
                markevery=30,
                markerfacecolor=face,
                markeredgecolor=color,
                linewidth=1.2,
                markersize=7,
                alpha=0.9,
            )
            proxy_a.append(
                Line2D(
                    [0],
                    [0],
                    color=color,
                    linestyle=ls,
                    marker=mk,
                    markerfacecolor=face,
                    markeredgecolor=color,
                    markersize=8,
                )
            )
            labs_a.append(rf"{name} ${phi:.2f}$")
    pdf_axes(axa, ymax=1.2e4)
    axa.set_xlim(1.2e-5, 1.1e-3)
    axa.set_ylim(1.0e2, 1.1e4)
    axa.legend(
        proxy_a,
        labs_a,
        loc="upper left",
        bbox_to_anchor=(0.0, 0.68),
        ncol=1,
        title=rf"$\beta={beta_show:.2f}$",
        fontsize=FS - 8,
        title_fontsize=LS - 2,
        frameon=False,
        borderpad=0.0,
        labelspacing=0.1,
        handletextpad=0.25,
    )
    label(axa, "a", dy=1.04)

    proxy_b, labs_b = [], []
    for phi, mk, ls in dens:
        ss = min(sel, key=lambda r: abs(r["phi"] - phi) + abs(r["beta"] - beta_show))
        rr = min(rnd, key=lambda r: abs(r["phi"] - phi) + abs(r["beta"] - beta_show))
        for r, color, fill, name in (
            (ss, sel_color, True, r"selective"),
            (rr, rnd_color, False, r"random"),
        ):
            face = color if fill else "none"
            axb.scatter(
                r["sr"],
                r["st"],
                marker=mk,
                edgecolors="k" if fill else color,
                facecolors=face,
                s=PS,
                linewidths=1.05,
                zorder=3,
            )
            _, _, _, rel, ok = fit_hb(r["sr"], r["st"])
            fitted = ok and np.isfinite(rel) and rel < 0.25
            if fitted:
                overlay_hb(axb, r["sr"], r["st"], color, ls)
            proxy_b.append(
                Line2D(
                    [0],
                    [0],
                    color=color,
                    linestyle=ls if fitted else "None",
                    marker=mk,
                    markerfacecolor=face,
                    markeredgecolor="k" if fill else color,
                    markersize=8,
                )
            )
            labs_b.append(rf"{name} ${phi:.2f}$")
    flow_axes(axb, xmin=7e-7, xmax=1.3e-2, ymin=2e-6, ymax=6e-3)
    axb.legend(
        proxy_b,
        labs_b,
        loc="lower right",
        ncol=1,
        title=rf"$\beta={beta_show:.2f}$",
        fontsize=FS - 6,
        title_fontsize=LS,
        frameon=False,
        borderpad=0.1,
        labelspacing=0.12,
        handletextpad=0.25,
    )
    label(axb, "b", dy=1.04)

    lu_s = {(round(r["phi"], 3), round(r["beta"], 3)): r for r in sel}
    lu_r = {(round(r["phi"], 3), round(r["beta"], 3)): r for r in rnd}
    axc.axvspan(0.48, 1.0, color="#f2d7d5", alpha=0.45, lw=0, zorder=0)
    axc.axvline(1.0, color="0.45", linewidth=0.9, linestyle=":", zorder=1)
    axc.axhline(0.0, color="0.35", linewidth=0.9, zorder=1)
    series_c = (
        (0.68, "s", "#1d7a6c", "none", "--"),
        (0.69, "D", "black", "black", "-"),
    )
    for phi_c, mk, col, face, ls in series_c:
        xs, ys = [], []
        for (p, b), ss in sorted(lu_s.items()):
            if abs(p - phi_c) > 1e-9:
                continue
            rr = lu_r.get((p, b))
            if not rr:
                continue
            xs.append(b)
            ys.append((ss["sigma_low"] - rr["sigma_low"]) * 1e4)
        axc.plot(xs, ys, linestyle=ls, color=col, linewidth=1.35, alpha=0.95, zorder=2)
        axc.scatter(
            xs,
            ys,
            marker=mk,
            edgecolors="black" if face != "none" else col,
            facecolors=face,
            s=PS,
            linewidths=1.2,
            zorder=3,
            label=rf"${phi_c:.2f}$",
        )
    axc.set_xlabel(r"$\beta=R_p/R_a$", fontsize=FS, labelpad=-2)
    axc.set_ylabel(r"$\Delta\sigma\times 10^{4}$", fontsize=FS)
    axc.set_ylim(-2.6, 3.8)
    axc.set_yticks([-2, -1, 0, 1, 2, 3])
    axc.legend(title=r"$\phi$", loc="upper right", **LEG)
    beta_axis(axc, "x")
    ticks(axc)
    axc.set_axisbelow(True)
    label(axc, "c", dy=1.04)
    save(fig, os.path.join(MAIN, "fig3"))


# ---------------------------------------------------------------------------
# Fig. 4
# ---------------------------------------------------------------------------
PE_ORDER = (8.0, 9.0, 10.0, 11.0, 12.0)
PE_STYLE = {
    8.0: ("#2166ac", "o"),
    9.0: ("#67a9cf", "s"),
    10.0: ("#222222", "D"),
    11.0: ("#ef8a62", "^"),
    12.0: ("#b2182b", "v"),
}


def load_pe_mean():
    """Completed Pe scan at alpha=0.5, phi=0.69, plus the Pe=10 production grid."""
    path = os.path.join(ROOT, "Pe_Scan", "flow_mean.csv")
    rows = []
    with open(path) as fh:
        for row in csv.DictReader(fh):
            rows.append(
                dict(
                    Pe=float(row["Pe"]),
                    beta=round(float(row["beta"]), 2),
                    rate=float(row["shear_rate"]),
                    sigma=float(row["sigma_xy_mean"]),
                    sem=float(row["sigma_xy_sem"]),
                )
            )
    return rows


def fig4(sel):
    fig = plt.figure(figsize=(13.6, 8.0))
    axa = plt.subplot2grid((2, 3), (0, 0))
    axb = plt.subplot2grid((2, 3), (0, 1))
    axc = plt.subplot2grid((2, 3), (0, 2))
    axd = plt.subplot2grid((2, 3), (1, 0))
    axe = plt.subplot2grid((2, 3), (1, 1))
    axf = plt.subplot2grid((2, 3), (1, 2))
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.08, top=0.90, wspace=0.58, hspace=0.46)

    for phi, sty in PHI_STYLES.items():
        pts = sorted([r for r in sel if abs(r["phi"] - phi) < 1e-9], key=lambda z: z["beta"])
        if not pts:
            continue
        xs, ys = [p["beta"] for p in pts], [p["sigma_low"] for p in pts]
        axa.plot(xs, ys, color=sty["color"], linewidth=1.0)
        axa.scatter(
            xs,
            ys,
            marker=sty["marker"],
            edgecolors="black",
            facecolors=sty["color"],
            s=PS,
            linewidths=1.1,
            alpha=0.99,
            label=rf"${phi:.2f}$",
        )
    axa.set_yscale("log")
    axa.set_ylim(4e-5, 4e-3)
    axa.set_xlabel(r"$\beta=R_p/R_a$", fontsize=FS + 2, labelpad=-2)
    axa.set_ylabel(r"$\langle\sigma_{xy}\rangle\,(\dot{\gamma}=10^{-6})$", fontsize=FS + 2)
    axa.legend(
        title=r"$\phi$",
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        **{**LEG, "fontsize": LS - 3, "title_fontsize": LS - 2, "columnspacing": 0.4, "handletextpad": 0.15},
    )
    beta_axis(axa, "x")
    ticks(axa)
    axa.set_axisbelow(True)
    label(axa, "a", dy=1.05)

    phis = [p for p in sorted({r["phi"] for r in sel}) if p >= 0.66]
    bs = sorted({r["beta"] for r in sel})
    Z = np.full((len(bs), len(phis)), np.nan)
    lu = {(round(r["phi"], 3), round(r["beta"], 3)): r["sigma_Y"] for r in sel}
    for j, b in enumerate(bs):
        for i, p in enumerate(phis):
            v = lu.get((round(p, 3), round(b, 3)))
            Z[j, i] = v if (v is not None and np.isfinite(v) and v > MINY) else np.nan
    Zm = np.ma.masked_invalid(Z)
    cmap = plt.cm.magma_r.copy()
    cmap.set_bad("white")
    valid = Z[np.isfinite(Z) & (Z > 0)]
    im = axb.pcolormesh(
        edges_lin(phis),
        edges_log(bs),
        Zm,
        cmap=cmap,
        norm=LogNorm(vmin=max(np.nanmin(valid), 1e-5) if valid.size else 1e-5, vmax=max(np.nanmax(Z), 1e-3)),
        shading="flat",
    )
    skew_pb = collect_skew_phi()
    S = np.full((len(bs), len(phis)), np.nan)
    for j, b in enumerate(bs):
        for i, p in enumerate(phis):
            S[j, i] = skew_pb.get((round(p, 3), round(b, 3)), np.nan)
    axb.set_xlabel(r"$\phi$", fontsize=FS + 2)
    axb.set_ylabel(r"$\beta=R_p/R_a$", fontsize=FS + 2)
    beta_axis(axb, "y")
    ticks(axb)
    PP, BB = np.meshgrid(phis, bs)
    axb.contour(PP, BB, S, levels=[0.5], colors="k", linestyles="--", linewidths=1.6, zorder=5)
    axb.text(0.668, 1.72, r"$\textbf{Fluid}$", fontsize=LS, ha="left", va="center", color="k", zorder=6)
    axb.text(0.714, 0.68, r"$\textbf{Glass}$", fontsize=LS, ha="center", va="center", color="w", zorder=6)
    label(axb, "b", dx=-0.18, dy=1.05)
    axb.set_title(r"$\sigma_Y$", fontsize=FS + 2)
    cb = fig.colorbar(im, ax=axb, pad=0.02, fraction=0.045, shrink=0.88)
    cb.set_ticks([5e-4, 1e-3, 2e-3])
    cb.set_ticklabels([r"$5\!\times\!10^{-4}$", r"$10^{-3}$", r"$2\!\times\!10^{-3}$"])
    cb.ax.tick_params(labelsize=LS - 4)

    phi = np.array([r["phi"] for r in sel])
    beta = np.array([r["beta"] for r in sel])
    sig = np.array([r["sigma_Y"] if np.isfinite(r["sigma_Y"]) else np.nan for r in sel])
    ok = np.isfinite(sig) & (sig > 5e-5)
    phi, beta, sig = phi[ok], beta[ok], sig[ok]

    def fit_side(mask):
        p, b, s = phi[mask], beta[mask], sig[mask]
        if p.size < 8:
            return None

        def yhat(params):
            phi0, c, A, delta = params
            x = p - (phi0 + c * np.log(b) ** 2)
            y = np.full_like(s, np.nan)
            g = x > 0
            y[g] = A * x[g] ** delta
            return y

        def resid(params):
            y = yhat(params)
            r = np.empty(len(s))
            g = np.isfinite(y) & (y > 0)
            r[g] = np.log(s[g]) - np.log(y[g])
            r[~g] = 4.0
            return r

        sol = least_squares(resid, [0.685, 0.08, 0.05, 1.2], bounds=([0.62, 0.0, 1e-6, 0.3], [0.73, 1.5, 5, 4]), max_nfev=8000)
        return p, b, s, sol.x

    # One marker per (β, 1/β) pair. Colour still separates the two branches.
    beta_markers = (
        (0.50, 2.00, "o"),
        (0.54, 1.86, "s"),
        (0.58, 1.73, "^"),
        (0.62, 1.61, "v"),
        (0.67, 1.49, "D"),
        (0.72, 1.39, "p"),
        (0.77, 1.29, "h"),
        (0.83, 1.20, "X"),
        (0.90, 1.12, "*"),
        (0.96, 1.04, "d"),
    )

    def marker_for(values):
        rb = np.round(np.asarray(values, float), 2)
        out = np.full(rb.shape, "o", dtype=object)
        for lo, hi, mk in beta_markers:
            out[(np.abs(rb - lo) <= 0.03) | (np.abs(rb - hi) <= 0.03)] = mk
        return out

    fit_handles = []
    for mask, col, lab in [(beta < 0.99, "#c0392b", r"large active"), (beta > 1.01, "#2471a3", r"small active")]:
        fit = fit_side(mask)
        if fit is None:
            continue
        p, b, s, pars = fit
        phi0, c, A, delta = pars
        x = p - (phi0 + c * np.log(b) ** 2)
        g = x > 0
        for mk in dict.fromkeys(marker_for(b[g])):
            m = g & (marker_for(b) == mk)
            axc.scatter(
                x[m],
                s[m],
                marker=mk,
                edgecolors="k",
                facecolors=col,
                s=36,
                linewidths=0.6,
                alpha=0.95,
                zorder=3,
            )
        xx = np.logspace(np.log10(max(x[g].min(), 3e-4)), np.log10(x[g].max()), 60)
        (line,) = axc.plot(xx, A * xx**delta, "-", color=col, linewidth=1.4, zorder=2)
        fit_handles.append(
            Line2D([], [], color=col, linewidth=1.4, label=lab + rf" ($c={c:.2f}$)")
        )
        del line
    axc.set_xscale("log")
    axc.set_yscale("log")
    xmin, xmax = axc.get_xlim()
    axc.set_xlim(xmin, max(xmax, 5.5e-2))
    axc.set_xticks([1e-2, 5e-2])
    axc.set_xticklabels([r"$10^{-2}$", r"$5\times 10^{-2}$"], fontsize=LS)
    axc.xaxis.set_minor_locator(LogLocator(base=10.0, subs=range(2, 10), numticks=12))
    axc.xaxis.set_minor_formatter(NullFormatter())
    axc.set_yticks([2e-4, 1e-3, 2e-3])
    axc.set_yticklabels([r"$2\times 10^{-4}$", r"$10^{-3}$", r"$2\times 10^{-3}$"], fontsize=LS)
    axc.yaxis.set_minor_locator(LogLocator(base=10.0, subs=range(2, 10), numticks=12))
    axc.yaxis.set_minor_formatter(NullFormatter())
    axc.set_xlabel(r"$\phi-\phi_G(\beta)$", fontsize=FS)
    axc.set_ylabel(r"$\sigma_Y$", fontsize=FS)
    axc.yaxis.set_label_coords(-0.02, 0.5)
    beta_handles = [
        Line2D(
            [], [], linestyle="None", marker=mk, markersize=7,
            markerfacecolor="0.25", markeredgecolor="k", markeredgewidth=0.6,
            label=rf"${lo:.2f},\,{hi:.2f}$",
        )
        for lo, hi, mk in beta_markers
    ]
    leg_fit = axc.legend(
        fit_handles,
        [h.get_label() for h in fit_handles],
        loc="upper left",
        frameon=False,
        fontsize=LS - 3,
        borderpad=0.1,
        labelspacing=0.15,
        handletextpad=0.3,
    )
    axc.add_artist(leg_fit)
    axc.legend(
        beta_handles,
        [h.get_label() for h in beta_handles],
        title=r"$\beta$",
        loc="lower right",
        ncol=2,
        frameon=False,
        fontsize=LS - 5,
        title_fontsize=LS,
        borderpad=0.02,
        labelspacing=0.1,
        handletextpad=0.2,
        columnspacing=0.4,
    )
    ticks(axc)
    axc.set_axisbelow(True)
    label(axc, "c", dy=1.05)

    grouped = {True: [], False: []}
    for r in sel:
        if abs(r["phi"] - 0.69) > 1e-9:
            continue
        _, phi_L, _, large = pdi_phiL(0.5, r["beta"])
        grouped[large].append((phi_L, r["sigma_low"], r["beta"]))
    branch_handles = []
    for large, col, lab in (
        (True, "#c0392b", r"large active"),
        (False, "#2471a3", r"small active"),
    ):
        pts = sorted(grouped[large])
        if not pts:
            continue
        xs, ys, bs = (np.array(v) for v in zip(*pts))
        axd.plot(xs, ys, color=col, linewidth=1.2, zorder=2)
        for mk in dict.fromkeys(marker_for(bs)):
            m = marker_for(bs) == mk
            axd.scatter(
                xs[m],
                ys[m],
                marker=mk,
                edgecolors="k",
                facecolors=col,
                s=36,
                linewidths=0.6,
                zorder=3,
            )
        branch_handles.append(Line2D([], [], color=col, linewidth=1.4, label=lab))
    axd.set_yscale("log")
    axd.set_ylim(4e-5, 2.5e-3)
    axd.set_xlabel(r"$\phi_{\mathrm{L}}/\phi$", fontsize=FS + 2)
    axd.set_ylabel(r"$\langle\sigma_{xy}\rangle(\dot\gamma=10^{-6})$", fontsize=FS + 2)
    leg_branch = axd.legend(
        branch_handles,
        [h.get_label() for h in branch_handles],
        loc="upper left",
        frameon=False,
        fontsize=LS - 3,
        borderpad=0.1,
        labelspacing=0.15,
        handletextpad=0.3,
    )
    axd.add_artist(leg_branch)
    axd.legend(
        beta_handles,
        [h.get_label() for h in beta_handles],
        title=r"$\beta$",
        loc="lower left",
        ncol=2,
        frameon=False,
        fontsize=LS - 5,
        title_fontsize=LS,
        borderpad=0.02,
        labelspacing=0.1,
        handletextpad=0.2,
        columnspacing=0.4,
    )
    ticks(axd)
    axd.set_axisbelow(True)
    label(axd, "d", dy=1.05)

    pe_rows = load_pe_mean()
    pe_handles = []
    for pe in PE_ORDER:
        color, marker = PE_STYLE[pe]
        pts = sorted(
            (r for r in pe_rows if r["Pe"] == pe and abs(np.log10(r["rate"]) + 6) < 1e-6),
            key=lambda r: r["beta"],
        )
        if not pts:
            continue
        xs = np.array([r["beta"] for r in pts])
        ys = np.array([r["sigma"] for r in pts])
        es = np.array([r["sem"] for r in pts])
        axe.errorbar(
            xs, ys, yerr=es, fmt="none", ecolor=color, elinewidth=0.7, capsize=1.4, zorder=2,
        )
        axe.plot(xs, ys, color=color, linewidth=1.0, zorder=2)
        axe.scatter(
            xs, ys, marker=marker, edgecolors="black", facecolors=color,
            s=36, linewidths=0.7, zorder=3,
        )
        pe_handles.append(
            Line2D(
                [], [], color=color, marker=marker, markersize=7, linewidth=1.2,
                markerfacecolor=color, markeredgecolor="k", markeredgewidth=0.6,
                label=rf"${pe:.0f}$",
            )
        )
    axe.set_yscale("log")
    axe.set_ylim(6e-6, 2.5e-3)
    axe.set_xlabel(r"$\beta=R_p/R_a$", fontsize=FS + 2, labelpad=-2)
    axe.set_ylabel(r"$\langle\sigma_{xy}\rangle\,(\dot{\gamma}=10^{-6})$", fontsize=FS + 2)
    axe.legend(
        pe_handles,
        [h.get_label() for h in pe_handles],
        title=r"$\mathrm{Pe}$",
        loc="lower left",
        ncol=2,
        frameon=False,
        fontsize=LS - 4,
        title_fontsize=LS - 3,
        labelspacing=0.1,
        handletextpad=0.2,
        columnspacing=0.4,
        borderpad=0.1,
    )
    beta_axis(axe, "x")
    ticks(axe)
    axe.set_axisbelow(True)
    label(axe, "e", dy=1.05)

    for pe in PE_ORDER:
        color, marker = PE_STYLE[pe]

        def branch(beta, pe=pe):
            pts = [
                r for r in pe_rows
                if r["Pe"] == pe and abs(r["beta"] - beta) < 1e-9
            ]
            pts.sort(key=lambda r: r["rate"])
            return (
                np.array([r["rate"] for r in pts]),
                np.array([r["sigma"] for r in pts]),
                np.array([r["sem"] for r in pts]),
            )

        r0, s0, e0 = branch(0.50)
        r2, s2, e2 = branch(2.00)
        if r0.size == 0 or r2.size == 0:
            continue
        ratio = s0 / s2
        err = ratio * np.sqrt((e0 / s0) ** 2 + (e2 / s2) ** 2)
        axf.errorbar(
            r0, ratio, yerr=err, fmt=marker + "-", color=color, ms=7, lw=1.4,
            markeredgecolor="k", markeredgewidth=0.5, capsize=2, elinewidth=0.8,
            label=rf"${pe:.0f}$",
        )
    axf.axhline(1.0, color="0.55", lw=0.8, ls=":")
    axf.set_xscale("log")
    axf.set_yscale("log")
    axf.set_xlim(5e-7, 1.5e-2)
    axf.set_ylim(0.7, 40)
    axf.set_xlabel(r"$\dot\gamma$", fontsize=FS + 2, labelpad=-2)
    axf.set_ylabel(
        r"$\langle\sigma_{xy}\rangle(\beta\!=\!0.50)\,/\,\langle\sigma_{xy}\rangle(\beta\!=\!2)$",
        fontsize=FS - 2,
    )
    axf.legend(
        title=r"$\mathrm{Pe}$",
        loc="upper right",
        frameon=False,
        fontsize=LS - 2,
        title_fontsize=LS - 1,
        labelspacing=0.15,
        handletextpad=0.3,
        borderpad=0.15,
    )
    axf.xaxis.set_minor_locator(LogLocator(base=10.0, subs=range(1, 10), numticks=12))
    ticks(axf)
    axf.set_axisbelow(True)
    label(axf, "f", dy=1.05)
    save(fig, os.path.join(MAIN, "fig4"))


# ---------------------------------------------------------------------------
# SI (only panels that are not already in the main figures)
# S1 near-monodisperse control + fluctuation maps
# S2 passive / selective / fully active at phi=0.69
# S3 structure negative control: Z, Q6, Morse load
# S4 Fig. 4 controls: failed collapses, neighbouring-density flow, viscosity, D2min
# ---------------------------------------------------------------------------
SUPPORT = os.path.join(ROOT, "vacc_analysis", "cluster_data")
PHI_SUP = {
    0.68: "#2a9d8f",
    0.69: "#e76f51",
    0.70: "#264653",
}


def ensemble_mean(path, keys):
    groups = defaultdict(list)
    with open(path) as fh:
        for row in csv.DictReader(fh):
            groups[(round(float(row["phi"]), 3), round(float(row["beta"]), 3))].append(row)
    out = []
    for (p, b), items in sorted(groups.items()):
        rec = {"phi": p, "beta": b}
        for k in keys:
            v = np.array(
                [float(x[k]) for x in items if x.get(k) not in ("", "nan", None)],
                float,
            )
            v = v[np.isfinite(v)]
            rec[k] = float(np.mean(v)) if len(v) else np.nan
            rec[k + "_sem"] = float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0
        out.append(rec)
    return out

def figS1(rows):
    beta = 0.96
    alphas = [
        (0.1, "navy", "o", "--"),
        (0.5, "darkgreen", "D", "-"),
        (0.9, "maroon", "H", "-."),
    ]
    pdf_dir = os.path.join(ROOT, "Fixed_phi", "shear_stress_pdfs")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.6))
    fig.subplots_adjust(left=0.08, right=0.97, bottom=0.08, top=0.95, wspace=0.34, hspace=0.38)
    axa, axb = axes[0]
    for a, col, mk, ls in alphas:
        fn = os.path.join(pdf_dir, f"phi_nr_{a:.2f}_size_{beta:0>4.2f}_sr_1.0e-06.csv")
        if os.path.isfile(fn):
            x, y = load_pdf(fn)
            axa.loglog(
                x,
                y,
                ls,
                color=col,
                marker=mk,
                markevery=50,
                markersize=6,
                markerfacecolor=col,
                markeredgecolor=col,
                linewidth=1.2,
                alpha=0.9,
                label=rf"${a:.1f}$",
            )
        r = nearest(rows, a, beta)
        axb.scatter(
            r["sr"],
            r["st"],
            marker=mk,
            s=PS,
            facecolors=col,
            edgecolors="k",
            linewidths=1.05,
            zorder=3,
            label=rf"${a:.1f}$",
        )
        overlay_hb(axb, r["sr"], r["st"], col, ls, max_rel=np.inf)
    pdf_axes(axa)
    axa.text(0.97, 0.97, rf"$\beta={beta:.2f}$", transform=axa.transAxes, ha="right", va="top", fontsize=LS)
    axa.legend(title=r"$\alpha=N_a/N$", loc="upper left", **LEG)
    label(axa, "a", dy=1.04)
    flow_axes(axb, ymin=1e-4, ymax=3e-2)
    axb.text(0.97, 0.06, rf"$\beta={beta:.2f}$", transform=axb.transAxes, ha="right", va="bottom", fontsize=LS)
    axb.legend(title=r"$\alpha=N_a/N$", loc="upper left", **LEG)
    label(axb, "b", dy=1.04)

    skew, kurt = collect_abs_moments()
    als = sorted({a for a, _ in skew})
    bs = sorted({b for _, b in skew})
    S = np.full((len(bs), len(als)), np.nan)
    K = np.full_like(S, np.nan)
    for j, b in enumerate(bs):
        for i, a in enumerate(als):
            S[j, i] = skew.get((a, b), np.nan)
            K[j, i] = kurt.get((a, b), np.nan)
    mask = (np.array(als) >= 0.1 - 1e-9) & (np.array(als) <= 0.9 + 1e-9)
    als_p = np.array(als)[mask]
    Sp, Kp = S[:, mask], K[:, mask]
    AA, BB = np.meshgrid(als_p, bs)
    for ax, Z, title, lab, letter in (
        (axes[1, 0], Sp, r"Skewness $\mathcal{S}_\sigma$", r"$\mathcal{S}_\sigma$", "c"),
        (axes[1, 1], Kp, r"Excess kurtosis $\mathcal{K}_\sigma$", r"$\mathcal{K}_\sigma$", "d"),
    ):
        ax.set_box_aspect(1)
        im = ax.pcolormesh(edges_lin(als_p), edges_log(bs), Z, cmap="coolwarm", vmin=-0.2, vmax=1.2, shading="flat")
        ax.contour(AA, BB, Z, levels=[0.5], colors="k", linestyles="--", linewidths=1.5)
        ax.text(0.62, 1.80, r"$\textbf{Fluid}$", fontsize=LS, ha="center", color="k")
        ax.text(0.38, 0.78, r"$\textbf{Glass}$", fontsize=LS, ha="center", color="k")
        ax.set_xlabel(r"$\alpha=N_a/N$", fontsize=FS + 2)
        ax.set_ylabel(r"$\beta=R_p/R_a$", fontsize=FS + 2)
        ax.set_title(title, fontsize=FS)
        beta_axis(ax, "y")
        ticks(ax)
        alpha_axis(ax)
        label(ax, letter, dx=-0.2)
        cb = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.8)
        cb.set_label(lab, fontsize=LS)
        cb.ax.tick_params(labelsize=LS)
    save(fig, os.path.join(SI, "figS1"))


def figS2():
    folders = {
        "selective": (
            os.path.join(ROOT, "Fixed_Pe", "shear_stress_pdfs", "active_passive", "data"),
            os.path.join(ROOT, "Fixed_Pe", "shear_stress", "active_passive", "data"),
            "crimson",
            "D",
            "-",
            True,
        ),
        "passive": (
            os.path.join(ROOT, "Fixed_Pe", "shear_stress_pdfs", "passive", "data"),
            os.path.join(ROOT, "Fixed_Pe", "shear_stress", "passive", "data"),
            "C0",
            "s",
            "--",
            False,
        ),
        "active": (
            os.path.join(ROOT, "Fixed_Pe", "shear_stress_pdfs", "active", "data"),
            os.path.join(ROOT, "Fixed_Pe", "shear_stress", "active", "data"),
            "C2",
            "^",
            "-.",
            False,
        ),
    }
    phi = 0.69
    betas = [0.50, 0.96, 2.00]
    fig, axes = newfig()
    letters = "abcdef"
    for col, b in enumerate(betas):
        axp, axf = axes[col], axes[col + 3]
        for name, (pdfdir, flowdir, c, mk, ls, fill) in folders.items():
            face = c if fill else "none"
            fn = os.path.join(pdfdir, f"phi_{phi:.2f}_size_{b:.2f}_sr_1.0e-06.csv")
            if os.path.isfile(fn):
                x, y = load_pdf(fn)
                axp.loglog(
                    x,
                    y,
                    ls,
                    color=c,
                    marker=mk,
                    markevery=50,
                    markersize=6,
                    markerfacecolor=face,
                    markeredgecolor=c,
                    linewidth=1.2,
                    alpha=0.9,
                    label=name,
                )
            fnf = os.path.join(flowdir, f"shear_stress_phi_{phi:.2f}_beta_{b:.2f}.csv")
            if os.path.isfile(fnf):
                sr, st = load_flow(fnf)
                axf.scatter(sr, st, marker=mk, s=PS, facecolors=face, edgecolors=c, linewidths=1.05, zorder=3, label=name)
                overlay_hb(axf, sr, st, c, ls, max_rel=np.inf)
        pdf_axes(axp, ymax=3e4)
        axp.set_xlim(1e-5, 2e-3)
        flow_axes(axf)
        if col != 0:
            axp.set_ylabel("")
            axf.set_ylabel("")
        axp.set_title(rf"$\beta={b:.2f}$", fontsize=LS, pad=3)
        axf.text(0.97, 0.06, rf"$\phi={phi:.2f}$", transform=axf.transAxes, ha="right", va="bottom", fontsize=FS - 2)
        label(axp, letters[col], dy=1.12)
        label(axf, letters[col + 3], dy=1.035)
        if col == 1:
            axp.legend(
                loc="upper left",
                frameon=True,
                fancybox=False,
                edgecolor="none",
                facecolor="white",
                framealpha=0.92,
                fontsize=FS - 6,
                labelspacing=0.12,
                handletextpad=0.25,
                borderpad=0.25,
            )
    fig.subplots_adjust(top=0.93, hspace=0.42)
    save(fig, os.path.join(SI, "figS2"))


def _scatter_line(ax, xs, ys, lab, col, mk, ls, fill):
    ax.plot(xs, ys, linestyle=ls, color=col, linewidth=1.3, zorder=2)
    ax.scatter(
        xs,
        ys,
        marker=mk,
        edgecolors="k" if fill else col,
        facecolors=col if fill else "none",
        s=PS,
        linewidths=1.1,
        zorder=3,
        label=lab,
    )


def figS3():
    # Z and Q6: current Fixed_Number_Ratio runs (gdot=1e-6, latter half, 20 frames, 3 replicas).
    # Z from vacc_analysis/pair_metrics.py (fixes the double counting / no-wrap / all-frames bugs of the
    # old contact_metrics_seperate.csv); Q6 recomputed on the same jobs and frames (q6_current.py).
    pm_path = os.path.join(SUPPORT, "fnr", "pair_metrics", "summary.csv")
    load = ensemble_mean(pm_path, ["load_large", "load_small"])
    zfix = ensemble_mean(pm_path, ["Z_large", "Z_small"])
    q6 = ensemble_mean(os.path.join(SUPPORT, "fnr", "q6_current", "q6_summary.csv"), ["Q6_large", "Q6_small"])

    def recast_z(phi):
        return [(r["beta"], r["Z_large"], r["Z_small"]) for r in zfix if abs(r["phi"] - phi) < 1e-9]

    def recast_q(phi):
        return [(r["beta"], r["Q6_large"], r["Q6_small"]) for r in q6 if abs(r["phi"] - phi) < 1e-9]

    def recast_load(phi):
        return [(r["beta"], r["load_large"], r["load_small"]) for r in load if abs(r["phi"] - phi) < 1e-9]

    def fold_branches(pts):
        la, sa = [], []
        for b, yL, yS in pts:
            x = max(b, 1.0 / b)
            (la if b < 1 else sa).append((x, yL, yS))
        la.sort()
        sa.sort()
        return la, sa

    def plot_pair(ax, la, sa, show_legend=False):
        specs = (
            (1, r"large, $\beta<1$", "#c0392b", "o", "--", False),
            (1, r"large, $\beta>1$", "#c0392b", "o", "-", True),
            (2, r"small, $\beta<1$", "#2471a3", "s", "--", False),
            (2, r"small, $\beta>1$", "#2471a3", "s", "-", True),
        )
        series = (la, sa, la, sa)
        ys_all = []
        for (idx, lab, col, mk, ls, fill), pts in zip(specs, series):
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[idx] for p in pts]
            ys_all.extend(ys)
            ax.plot(xs, ys, linestyle=ls, color=col, linewidth=1.4, zorder=2)
            ax.scatter(
                xs,
                ys,
                marker=mk,
                edgecolors=col if not fill else "k",
                facecolors="none" if not fill else col,
                s=PS,
                linewidths=1.15,
                zorder=3,
                label=lab if show_legend else None,
            )
        return ys_all

    fig, axes = plt.subplots(2, 3, figsize=(12.8, 7.6))
    fig.subplots_adjust(left=0.07, right=0.93, bottom=0.16, top=0.90, wspace=0.32, hspace=0.28)
    letters = "abcdef"
    ylabels = (r"coordination $Z$", r"$Q_6$", r"mean contact load")
    getters = (recast_z, recast_q, recast_load)
    col_ys = [[], [], []]
    for row, phi in enumerate((0.68, 0.69)):
        for col, (ylab, getter) in enumerate(zip(ylabels, getters)):
            ax = axes[row, col]
            la, sa = fold_branches(getter(phi))
            col_ys[col].extend(plot_pair(ax, la, sa, show_legend=(row == 0 and col == 0)))
            ax.set_xlim(0.92, 2.12)
            ax.set_xticks([1.0, 1.2, 1.5, 2.0])
            ticks(ax)
            ax.set_axisbelow(True)
            ax.set_ylabel(ylab, fontsize=FS)
            if row == 1:
                ax.set_xlabel(r"$\max(\beta,1/\beta)$", fontsize=FS)
            label(ax, letters[row * 3 + col], dy=1.04)
    pads = (0.10, 0.10, 0.12)
    for col, pad in enumerate(pads):
        vals = col_ys[col]
        ymin, ymax = min(vals), max(vals)
        span = ymax - ymin
        for ax in axes[:, col]:
            ax.set_ylim(ymin - pad * span, ymax + pad * span)
    for row, phi in enumerate((0.68, 0.69)):
        axes[row, 2].text(
            1.12,
            0.5,
            rf"$\phi={phi:.2f}$",
            transform=axes[row, 2].transAxes,
            rotation=90,
            va="center",
            ha="center",
            fontsize=FS,
        )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.005),
        frameon=False,
        fontsize=LS - 1,
        handlelength=1.8,
        handletextpad=0.35,
        columnspacing=1.6,
        borderpad=0.2,
    )
    save(fig, os.path.join(SI, "figS3"))


def figS4(rows, sel):
    fig, axes = plt.subplots(3, 2, figsize=(12, 10.4))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.07, top=0.97, wspace=0.34, hspace=0.40)
    axa, axb = axes[0]
    for r in rows:
        c = "#c0392b" if r["large_is_active"] else "#2471a3"
        mk = "o" if r["large_is_active"] else "s"
        y = max(r["sigma_low"], FLOOR)
        axa.scatter(r["pdi"], y, c=c, marker=mk, s=0.55 * PS, alpha=0.35, edgecolors="none", zorder=2)
        axb.scatter(r["phi_a"], y, c=c, marker=mk, s=0.55 * PS, alpha=0.35, edgecolors="none", zorder=2)
    grouped = {True: [], False: []}
    for r in rows:
        if abs(r["alpha"] - 0.5) > 1e-9:
            continue
        grouped[r["large_is_active"]].append((r["pdi"], r["phi_a"], r["sigma_low"]))
    for large, col, mk, lab in (
        (True, "#c0392b", "o", r"large active"),
        (False, "#2471a3", "s", r"small active"),
    ):
        pts = sorted(grouped[large])
        if not pts:
            continue
        pdi, phi_a, y = zip(*pts)
        y = np.maximum(y, FLOOR)
        axa.plot(pdi, y, color=col, linewidth=1.2, zorder=3)
        axa.scatter(pdi, y, marker=mk, edgecolors="k", facecolors=col, s=PS, linewidths=0.8, zorder=4, label=lab)
        axb.plot(phi_a, y, color=col, linewidth=1.2, zorder=3)
        axb.scatter(phi_a, y, marker=mk, edgecolors="k", facecolors=col, s=PS, linewidths=0.8, zorder=4, label=lab)
    axa.set_xlabel(r"$\mathrm{PDI}$", fontsize=FS)
    axb.set_xlabel(r"$\phi_{\mathrm{a}}/\phi$", fontsize=FS)
    for ax, letter in zip((axa, axb), "ab"):
        ax.set_yscale("log")
        ax.set_ylim(8e-5, 2.2e-3)
        ax.set_ylabel(r"$\langle\sigma_{xy}\rangle(\dot\gamma=10^{-6})$", fontsize=FS)
        ticks(ax)
        ax.set_axisbelow(True)
        label(ax, letter, dy=1.04)
    axa.legend(loc="upper right", **LEG)

    for ax, phi, lab in ((axes[1, 0], 0.68, "c"), (axes[1, 1], 0.69, "d")):
        proxies, labs = [], []
        for b, col, mk in MIXED_FLOW:
            face = "none" if b < 1 else col
            proxies.append(
                Line2D(
                    [0],
                    [0],
                    marker=mk,
                    color="none",
                    markerfacecolor=face,
                    markeredgecolor=col,
                    markersize=np.sqrt(PS),
                )
            )
            labs.append(rf"${b:.2f}$")
            pts = [r for r in sel if abs(r["phi"] - phi) < 1e-9 and abs(r["beta"] - b) < 0.011]
            if not pts:
                continue
            r = pts[0]
            ax.scatter(r["sr"], r["st"], marker=mk, edgecolor=col, facecolor=face, s=PS, linewidths=1.0, alpha=0.9)
            overlay_hb(ax, r["sr"], r["st"], col, "--" if b < 1 else "-", max_rel=np.inf)
        flow_axes(ax)
        ax.text(0.97, 0.90, rf"$\phi={phi:.2f}$", transform=ax.transAxes, ha="right", va="top", fontsize=FS - 2)
        label(ax, lab, dy=1.04)
        if phi == 0.68:
            ax.legend(
                proxies,
                labs,
                title=r"$\beta=R_p/R_a$",
                loc="upper left",
                ncol=2,
                fontsize=FS - 6,
                title_fontsize=LS,
                frameon=False,
                columnspacing=0.3,
            )

    axe, axf = axes[2]
    by_phi = defaultdict(list)
    with open(os.path.join(SUPPORT, "fnr", "hb", "hb_full.csv")) as fh:
        for row in csv.DictReader(fh):
            by_phi[round(float(row["phi"]), 3)].append(row)
    for phi, col in PHI_SUP.items():
        pts = sorted(by_phi.get(phi, []), key=lambda r: float(r["beta"]))
        if not pts:
            continue
        b = np.array([float(r["beta"]) for r in pts])
        eta = np.array([float(r["eta_low"]) for r in pts])
        axe.plot(b, eta, "o-", color=col, ms=7, lw=1.2, label=rf"$\phi={phi:.2f}$")
    axe.set_yscale("log")
    axe.set_ylim(8, 5e3)
    axe.set_ylabel(r"$\eta(\dot\gamma=10^{-6})$", fontsize=FS)
    shade_beta(axe)
    axe.set_xlabel(r"$\beta=R_p/R_a$", fontsize=FS, labelpad=-2)
    beta_axis(axe, "x")
    ticks(axe)
    axe.set_axisbelow(True)
    axe.legend(
        loc="upper right",
        ncol=3,
        fontsize=LS - 1,
        frameon=False,
        handletextpad=0.25,
        columnspacing=0.9,
        borderpad=0.1,
        labelspacing=0.1,
        handlelength=1.4,
    )
    label(axe, "e", dy=1.04)

    dsel = ensemble_mean(
        os.path.join(SUPPORT, "fnr", "species_dynamics", "summary.csv"),
        ["d2min_large", "d2min_small"],
    )
    rnd_path = os.path.join(SUPPORT, "rand", "species_dynamics", "summary.csv")
    rnd = ensemble_mean(rnd_path, ["d2min_large", "d2min_small"]) if os.path.isfile(rnd_path) else []
    shade_beta(axf)
    pts = [r for r in dsel if abs(r["phi"] - 0.69) < 1e-9]
    b = np.array([r["beta"] for r in pts])
    axf.errorbar(
        b,
        [r["d2min_large"] for r in pts],
        yerr=[r["d2min_large_sem"] for r in pts],
        fmt="s-",
        color="#c0392b",
        ms=7,
        lw=1.2,
        label=r"large",
    )
    axf.errorbar(
        b,
        [r["d2min_small"] for r in pts],
        yerr=[r["d2min_small_sem"] for r in pts],
        fmt="o--",
        color="#2471a3",
        ms=7,
        lw=1.2,
        mfc="none",
        label=r"small",
    )
    rp = [r for r in rnd if abs(r["phi"] - 0.69) < 1e-9]
    if rp:
        br = np.array([r["beta"] for r in rp])
        axf.plot(br, [r["d2min_large"] for r in rp], "k:", lw=1.4, label=r"random, large")
        axf.plot(br, [r["d2min_small"] for r in rp], color="0.4", ls="-.", lw=1.4, label=r"random, small")
    axf.set_yscale("log")
    axf.set_xlabel(r"$\beta=R_p/R_a$", fontsize=FS, labelpad=-2)
    axf.set_ylabel(r"$D^2_{\min}$", fontsize=FS)
    beta_axis(axf, "x")
    ticks(axf)
    axf.yaxis.set_minor_formatter(NullFormatter())
    axf.set_axisbelow(True)
    axf.legend(
        loc="center",
        bbox_to_anchor=(0.52, 0.58),
        ncol=2,
        title=r"$\phi=0.69$",
        fontsize=FS - 7,
        title_fontsize=LS - 1,
        frameon=True,
        fancybox=False,
        edgecolor="none",
        facecolor="white",
        framealpha=0.92,
        borderpad=0.25,
        labelspacing=0.15,
        handletextpad=0.35,
        columnspacing=0.8,
    )
    label(axf, "f", dy=1.04)
    save(fig, os.path.join(SI, "figS4"))


def load_flow_full(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    sr = np.array([float(r["shear_rate"]) for r in rows], float)
    st = np.array([float(r["sigma_xy_mean"]) for r in rows], float)
    sem_key = "sigma_xy_sem" if rows and "sigma_xy_sem" in rows[0] else None
    se = np.array([float(r[sem_key]) if sem_key else 0.0 for r in rows], float)
    return sr, st, se


def collect_flow_dir(folder):
    rx = re.compile(r"shear_stress_nr_([0-9.]+)_beta_([0-9.]+)\.csv$")
    out = {}
    for path in glob.glob(os.path.join(folder, "shear_stress_nr_*.csv")):
        m = rx.search(os.path.basename(path))
        if not m:
            continue
        a, b = float(m.group(1)), float(m.group(2))
        sr, st, se = load_flow_full(path)
        out[(round(a, 2), round(b, 2))] = dict(sr=sr, st=st, se=se, path=path)
    return out


def collect_phi_flow_dir(folder):
    rx = re.compile(r"shear_stress_phi_([0-9.]+)_beta_([0-9.]+)\.csv$")
    out = {}
    for path in glob.glob(os.path.join(folder, "shear_stress_phi_*.csv")):
        m = rx.search(os.path.basename(path))
        if not m:
            continue
        phi, b = float(m.group(1)), float(m.group(2))
        sr, st, se = load_flow_full(path)
        out[(round(phi, 2), round(b, 2))] = dict(sr=sr, st=st, se=se, path=path)
    return out


def figS6():
    """Finite-size check: N=1000 vs 8000 vs 27000 at φ=0.69, Pe=10."""
    n1000 = collect_flow_dir(os.path.join(ROOT, "Fixed_phi", "shear_stress"))
    n8000 = collect_flow_dir(os.path.join(HERE, "data", "n8000", "shear_stress"))
    n27000 = collect_flow_dir(os.path.join(HERE, "data", "n27000", "shear_stress"))
    if not n8000:
        print("skip figS6: no N=8000 CSVs")
        return
    if not n27000:
        print("skip figS6: no N=27000 CSVs")
        return

    # Color encodes N; marker still marks the panel composition.
    flow_betas = [
        (0.50, "o"),
        (0.96, "D"),
        (2.00, "s"),
    ]
    alpha_panels = [
        (0.10, "o"),
        (0.50, "D"),
        (0.90, "H"),
    ]
    sizes = (
        (1000, n1000, "#5d6d7e", "none", "--", 3, 1.15),
        (8000, n8000, "#1f6f8b", "fill", "-", 4, 1.15),
        (27000, n27000, "#c0392b", "fill", "-.", 5, 1.35),
    )
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 8.2))
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.10, top=0.90, wspace=0.34, hspace=0.38)
    letters = "abcdef"
    nleg = {**LEG, "fontsize": LS - 2, "labelspacing": 0.05}

    for col, (beta, mk) in enumerate(flow_betas):
        ax = axes[0, col]
        key = (0.50, round(beta, 2))
        for N, data, colr, face, ls, z, lw in sizes:
            rec = data.get(key)
            if rec is None:
                continue
            fill = "none" if face == "none" else colr
            ax.scatter(
                rec["sr"],
                rec["st"],
                marker=mk,
                s=PS if N < 27000 else PS + 8,
                facecolors=fill,
                edgecolors=colr,
                linewidths=lw,
                zorder=z,
                label=rf"$N={N}$",
            )
            overlay_hb(ax, rec["sr"], rec["st"], colr, ls, max_rel=np.inf)
        flow_axes(ax, ymin=3e-6, ymax=8e-3)
        ax.text(
            0.97,
            0.06,
            rf"$\alpha=0.5,\ \beta={beta:.2f}$",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=LS,
        )
        if col != 0:
            ax.set_ylabel("")
        label(ax, letters[col], dy=1.06)
        ax.legend(loc="upper left", **nleg)

    for col, (alpha, mk) in enumerate(alpha_panels):
        ax = axes[1, col]
        for N, data, colr, face, ls, z, lw in sizes:
            pts = []
            for (a, b), rec in data.items():
                if abs(a - alpha) > 1e-9:
                    continue
                pts.append((b, sigma_low(rec["sr"], rec["st"]), rec))
            pts.sort()
            if not pts:
                continue
            xs = np.array([p[0] for p in pts], float)
            ys = np.maximum([p[1] for p in pts], FLOOR)
            yerr = []
            for _, _, rec in pts:
                i = int(np.argmin(np.abs(np.log10(rec["sr"]) - np.log10(1e-6))))
                yerr.append(float(rec["se"][i]) if rec["se"].size else 0.0)
            yerr = np.array(yerr, float)
            ax.plot(xs, ys, linestyle=ls, color=colr, linewidth=1.3, zorder=2)
            if N == 1000 and np.any(yerr > 0):
                ax.errorbar(
                    xs,
                    ys,
                    yerr=yerr,
                    fmt="none",
                    ecolor=colr,
                    elinewidth=0.9,
                    capsize=2,
                    zorder=3,
                )
            fill = "none" if face == "none" else colr
            ax.scatter(
                xs,
                ys,
                marker=mk,
                s=PS if N < 27000 else PS + 8,
                facecolors=fill,
                edgecolors=colr,
                linewidths=lw,
                zorder=z,
                label=rf"$N={N}$",
            )
        ax.set_yscale("log")
        ax.set_ylim(1.5e-6, 2.5e-3)
        shade_beta(ax)
        beta_axis(ax, "x")
        ticks(ax)
        ax.set_axisbelow(True)
        ax.set_xlabel(r"$\beta=R_p/R_a$", fontsize=FS + 2, labelpad=-2)
        ax.set_ylabel(r"$\langle\sigma_{xy}\rangle\,(\dot{\gamma}=10^{-6})$", fontsize=FS)
        if col != 0:
            ax.set_ylabel("")
        if col == 0:
            ax.text(
                0.04,
                0.08,
                rf"$\alpha={alpha:.1f}$",
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=LS,
            )
            ax.legend(loc="lower right", **nleg)
        else:
            ax.text(
                0.97,
                0.92,
                rf"$\alpha={alpha:.1f}$",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=LS,
            )
            ax.legend(loc="lower left", **nleg)
        label(ax, letters[col + 3], dy=1.05)

    save(fig, os.path.join(SI, "figS6"))


# ---------------------------------------------------------------------------
# Fig. S5 snapshots: zero-shear (equilibrated) configurations, propulsion arrows
# ---------------------------------------------------------------------------
SNAP_DIR = os.path.join(HERE, "data", "stokes", "snapshots")
SNAP_KT, SNAP_PE, SNAP_R0, SNAP_A0 = 1e-4, 10.0, 0.5, 1.0
SNAP_HALF_SLAB = 0.3  # half-thickness of the snapshot slab (same for all systems)
SNAP_VREF = SNAP_PE * SNAP_A0 * 3.0 * SNAP_KT / SNAP_A0**2  # reference swim speed 3e-3


def _snap_radii(beta, alpha=0.5):
    """Radii of types A,B (active small/big) and C,D (passive small/big); same as the run scripts."""
    ra = SNAP_R0 / (alpha + (1.0 - alpha) * beta**3) ** (1.0 / 3.0)
    rc = beta * ra
    return np.array([ra, np.sqrt(2.0) * ra, rc, np.sqrt(2.0) * rc])


def _snap_swim_speed(model, radius):
    """Free swim speed v0_i of an active particle of this radius in each mobility convention."""
    if model in ("reference", "fixed_v0"):
        return SNAP_VREF  # mu=1 reference, or Stokes drag with uniform v0
    mu = SNAP_R0 / radius  # Stokes drag, species Pe fixed in own diameter
    d_r = 3.0 * mu * SNAP_KT / (2.0 * radius) ** 2
    return SNAP_PE * 2.0 * radius * d_r


def _quat_rotate_x(q):
    """Body x-axis (propulsion direction) rotated by HOOMD quaternions (w, x, y, z)."""
    w, u = q[:, 0], q[:, 1:]
    ex = np.zeros_like(u)
    ex[:, 0] = 1.0
    return (2.0 * np.sum(u * ex, 1)[:, None] * u + (w * w - np.sum(u * u, 1))[:, None] * ex
            + 2.0 * w[:, None] * np.cross(u, ex))


def _snap_type_colors(color):
    """Face/edge RGBA per type A,B,C,D: active small/large = light/dark shade of the beta colour,
    passive small/large = light/dark grey."""
    c = np.array(matplotlib.colors.to_rgba(color))
    mix = lambda w: tuple((1 - w) * c[:3] + w) + (1.0,)
    fills = np.array([mix(0.78), mix(0.12), matplotlib.colors.to_rgba("0.91"), matplotlib.colors.to_rgba("0.52")])
    edges = np.array([c, c, matplotlib.colors.to_rgba("0.35"), matplotlib.colors.to_rgba("0.35")])
    return fills, edges


def snapshot_panel(ax, model, beta, color, window, arrow_scale):
    """Thin slab |z| < SNAP_HALF_SLAB of the equilibrated, unsheared state with propulsion arrows.

    Particles whose centres lie in the slab are drawn at their FULL radius R_i (not the mid-plane
    cross-section, which made the sqrt(2)-bidisperse subtypes indistinguishable), painted in
    order of increasing z; arrows are v0_i * n_i projected on the x-y plane (active particles only)."""
    from matplotlib.collections import EllipseCollection

    d = np.load(os.path.join(SNAP_DIR, f"{model}_beta{beta:.1f}_idx0_equilibrium.npz"))
    Lx, Ly = float(d["box"][0]), float(d["box"][1])
    assert np.allclose(d["box"][3:], 0.0)
    pos, tid = d["position"], d["typeid"]
    R = _snap_radii(beta)[tid]
    keep = np.abs(pos[:, 2]) < SNAP_HALF_SLAB
    order = np.argsort(pos[keep, 2])  # deeper particles first, nearer (larger z) on top
    pos, tid, R = pos[keep][order], tid[keep][order], R[keep][order]
    rc = R
    nvec = _quat_rotate_x(d["orientation"][keep][order])
    h = window / 2.0
    xs, ys, rs, ts, home = [], [], [], [], []
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            x, y = pos[:, 0] + i * Lx, pos[:, 1] + j * Ly
            m = (np.abs(x) < h + rc) & (np.abs(y) < h + rc)
            xs.append(x[m]); ys.append(y[m]); rs.append(rc[m]); ts.append(tid[m])
            home.append(np.where(m)[0] if (i, j) == (0, 0) else np.array([], int))
    x, y, r, t = (np.concatenate(v) for v in (xs, ys, rs, ts))
    zz = np.concatenate([pos[(np.abs(pos[:, 0] + i * Lx) < h + rc) & (np.abs(pos[:, 1] + j * Ly) < h + rc), 2]
                         for i in (-1, 0, 1) for j in (-1, 0, 1)])
    o = np.argsort(zz, kind="stable")
    x, y, r, t = x[o], y[o], r[o], t[o]
    fills, edges = _snap_type_colors(color)
    fill, edge = fills[t], edges[t]
    ax.add_collection(EllipseCollection(2 * r, 2 * r, np.zeros_like(r), units="xy", offsets=np.c_[x, y],
                                        offset_transform=ax.transData, facecolors=fill, edgecolors=edge,
                                        linewidths=0.5))
    # arrows from home images whose centres lie inside the window
    idx = home[4]
    sel = idx[(np.abs(pos[idx, 0]) < h) & (np.abs(pos[idx, 1]) < h) & (tid[idx] < 2)]
    v0 = np.array([_snap_swim_speed(model, rr) for rr in _snap_radii(beta)])[tid[sel]]
    vx, vy = v0 * nvec[sel, 0], v0 * nvec[sel, 1]
    q = ax.quiver(pos[sel, 0], pos[sel, 1], vx, vy, angles="xy", scale_units="xy", scale=arrow_scale,
                  color="k", edgecolor="w", linewidth=0.3, width=0.0055, headwidth=3.6, headlength=4.0,
                  headaxislength=3.6, zorder=4)
    ax.set_xlim(-h, h)
    ax.set_ylim(-h, h)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    inwin = (np.abs(pos[:, 0]) < h) & (np.abs(pos[:, 1]) < h)
    return q, dict(n_drawn=int(len(x)), n_arrows=int(len(sel)), v0=sorted(set(np.round(v0, 6))),
                   centres_in_window_per_type=np.bincount(tid[inwin], minlength=4).tolist())


def figS5(snap_betas=(0.50, 2.00), out_name="figS5"):
    """Production (mu=1) versus two Stokes-drag controls at alpha=0.5, phi=0.69.

    species_pe: species Peclet fixed in each mover's own diameter (v0 ~ 1/R^2, f ~ 1/R).
    fixed_v0:   one swim speed v0 = 3e-3 for every mover (f ~ R).
    """

    def load_stokes(name):
        out = defaultdict(lambda: {"sr": [], "st": [], "se": []})
        with open(os.path.join(HERE, "data", "stokes", name)) as fh:
            for row in csv.DictReader(fh):
                beta = round(float(row["beta"]), 2)
                out[beta]["sr"].append(float(row["shear_rate"]))
                out[beta]["st"].append(float(row["sigma"]))
                out[beta]["se"].append(float(row["sem"]))
        for beta in out:
            order = np.argsort(out[beta]["sr"])
            for key in ("sr", "st", "se"):
                out[beta][key] = np.array(out[beta][key], float)[order]
        return out

    prod = {}
    for beta, name in ((0.50, "0.50"), (2.00, "2.00")):
        g, s = load_flow(os.path.join(ROOT, "Fixed_phi", "shear_stress", f"shear_stress_nr_0.50_beta_{name}.csv"))
        with open(os.path.join(ROOT, "Fixed_phi", "shear_stress", f"shear_stress_nr_0.50_beta_{name}.csv")) as fh:
            rows = list(csv.DictReader(fh))
        prod[beta] = {"sr": g, "st": s, "se": np.array([float(r["sigma_xy_sem"]) for r in rows], float)}

    # (data, label, marker, linestyle, filled)
    setups = (
        (prod, r"Reference model, $\mu=1$ ($f_L/f_S=1$)", "o", "-", True),
        (load_stokes("alpha0.50_phi0.69_fixed_v0.csv"), r"Stokes drag, fixed $v_0$ ($f_L/f_S=2$)", "D", ":", False),
        (load_stokes("alpha0.50_phi0.69_species_pe.csv"), r"Stokes drag, fixed $\mathrm{Pe}_i$ ($f_L/f_S=1/2$)", "s", "--", False),
    )
    beta_styles = ((0.50, "darkred", "large active"), (2.00, "darkblue", "small active"))

    # top row (a, b) keeps the original 10.6 x 4.8 in geometry; snapshot rows are added below
    row_h, key_h = 3.55, 0.45 + 0.32 * len(snap_betas)
    H = 4.8 + row_h * len(snap_betas) + key_h
    fig = plt.figure(figsize=(10.6, H))
    base = H - 4.8
    gs = fig.add_gridspec(1, 2, left=0.10, right=0.98, bottom=(base + 0.16 * 4.8) / H,
                          top=(base + 0.88 * 4.8) / H, wspace=0.32)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    ax = axes[0]
    for data, lab, mk, ls, filled in setups:
        for beta, color, _ in beta_styles:
            d = data[beta]
            ax.errorbar(
                d["sr"], d["st"], yerr=d["se"], fmt=mk + ls, color=color, ms=7, lw=1.6,
                mfc=color if filled else "none", mew=1.4, capsize=2, zorder=3 if filled else 2,
            )
    flow_axes(ax, ymin=2e-6, ymax=8e-3)
    setup_handles = [
        Line2D([], [], color="0.15", marker=mk, linestyle=ls, ms=7, lw=1.6,
               mfc="0.15" if filled else "none", mew=1.4, label=lab)
        for _, lab, mk, ls, filled in setups
    ]
    beta_handles = [
        Line2D([], [], color=color, lw=3, label=rf"$\beta={beta:g}$ ({who})")
        for beta, color, who in beta_styles
    ]
    ax.legend(handles=beta_handles, frameon=False, fontsize=LS - 4, loc="upper left")
    ax.set_title(r"$\alpha=0.5,\ \phi=0.69$", fontsize=LS)
    label(ax, "a", dy=1.08)

    ax = axes[1]
    for data, lab, mk, ls, filled in setups:
        a, b = data[0.50], data[2.00]
        ratio = a["st"] / b["st"]
        err = ratio * np.sqrt((a["se"] / a["st"]) ** 2 + (b["se"] / b["st"]) ** 2)
        ax.errorbar(
            a["sr"], ratio, yerr=err, fmt=mk + ls, color="0.15", ms=8, lw=1.6,
            mfc="0.15" if filled else "none", mew=1.5, capsize=2, label=lab,
        )
    ax.axhline(1.0, color="0.55", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(5e-7, 1.5e-2)
    ax.set_xlabel(r"$\dot\gamma$", fontsize=FS + 2, labelpad=-2)
    ax.set_ylabel(r"$|\sigma|(\beta=0.5)\,/\,|\sigma|(\beta=2)$", fontsize=FS)
    ax.tick_params(axis="both", labelsize=LS, direction="in", which="both")
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=range(1, 10), numticks=12))
    ax.tick_params(axis="x", which="minor", direction="in", length=2)
    ax.legend(handles=setup_handles, frameon=False, fontsize=LS - 5, loc="upper right")
    ax.set_title("large active / small active", fontsize=LS)
    label(ax, "b", dy=1.08)

    # snapshots: zero-shear equilibrated state, idx 0, same physical window (N=1000 box) for all
    snap_setups = (
        ("reference", "Reference model", r"$f_L/f_S=1$"),
        ("fixed_v0", r"Stokes drag, fixed $v_0$", r"$f_L/f_S=2$"),
        ("fixed_pe", r"Stokes drag, fixed $\mathrm{Pe}_i$", r"$f_L/f_S=1/2$"),
    )
    window = float(np.load(os.path.join(SNAP_DIR, "reference_beta0.5_idx0_equilibrium.npz"))["box"][0])
    arrow_scale = SNAP_VREF / 1.0  # v0 = 3e-3 drawn as one reference diameter a0
    w_in, gap_in, left_in = 3.0, 0.32, 0.62
    letters = iter("cdefghijk")
    bcol = dict((b, c) for b, c, _ in beta_styles)
    for row, beta in enumerate(snap_betas):
        y0 = H - 4.8 - row_h * (row + 1) + 0.12
        for col, (model, title, ratio) in enumerate(snap_setups):
            ax = fig.add_axes([(left_in + col * (w_in + gap_in)) / 10.6, y0 / H, w_in / 10.6, w_in / H])
            q, info = snapshot_panel(ax, model, beta, bcol[beta], window, arrow_scale)
            print("figS5 snapshot", model, beta, info)
            ax.set_title(title + "\n" + ratio + (rf", $\beta={beta:g}$" if len(snap_betas) > 1 else ""),
                         fontsize=LS - 3, pad=4)
            label(ax, next(letters), dx=-0.12, dy=1.10)
            if col == 0:
                ax.set_ylabel(r"$y$", fontsize=LS - 3, labelpad=2)
            if row == len(snap_betas) - 1:
                ax.set_xlabel(r"$x$", fontsize=LS - 3, labelpad=2)
    ax.quiverkey(q, 0.84, (0.12 + 0.30 * len(snap_betas)) / H, SNAP_VREF, r"$v_0=3\times10^{-3}$", labelpos="E",
                 coordinates="figure", fontproperties={"size": LS - 4})
    from matplotlib.patches import Patch
    key_handles = []
    for b in snap_betas:
        fills, edges = _snap_type_colors(bcol[b])
        dia = 2.0 * _snap_radii(b)
        pre = rf"$\beta={b:g}$: " if len(snap_betas) > 1 else ""
        for k, who in ((1, "active"), (0, "active"), (3, "passive"), (2, "passive")):
            key_handles.append(Patch(facecolor=fills[k], edgecolor=edges[k],
                                     label=(pre if k == 1 else "") + rf"{who}, $d={dia[k]:.2f}$"))
    fig.legend(handles=key_handles, loc="lower left", bbox_to_anchor=(0.05, 0.12 / H), ncol=4,
               frameon=False, fontsize=LS - 4, handlelength=1.0, handletextpad=0.4, columnspacing=1.0)
    fig.text(0.05, 0.02 / H + 0.005, r"before shear ($\dot\gamma=0$), slab $|z|<0.3$ (full radii); arrows: $v_{0,i}\,\hat{\mathbf{n}}_i$ projected on $x$-$y$",
             fontsize=LS - 4, color="0.25")
    save(fig, os.path.join(SI, out_name))


def figS7():
    """Finite-size check on the Fixed_Number_Ratio φ scan: N=1000 vs 8000 vs 27000."""
    n1000 = collect_phi_flow_dir(os.path.join(ROOT, "Fixed_Pe", "shear_stress", "active_passive", "data"))
    n8000 = collect_phi_flow_dir(os.path.join(HERE, "data", "fnr", "n8000", "shear_stress"))
    n27000 = collect_phi_flow_dir(os.path.join(HERE, "data", "fnr", "n27000", "shear_stress"))
    if not n8000 or not n27000:
        print("skip figS7: missing FNR LargeN CSVs")
        return

    # Colour is the swap: large motile versus small motile.
    # Line style and fill are the system size.
    branches = (
        (0.50, "o", "#8b1e3f", r"$\beta=0.50$"),
        (2.00, "s", "#1a5276", r"$\beta=2.00$"),
    )
    sizes = (
        (1000, n1000, "none", "--", 3, 1.15, 0),
        (8000, n8000, "fill", "-", 4, 1.2, 0),
        (27000, n27000, "fill", "-.", 5, 1.45, 10),
    )
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.14, top=0.96)
    handles = []

    for beta, mk, colr, blab in branches:
        for N, data, face, ls, z, lw, ds in sizes:
            pts = []
            for (phi, b), rec in data.items():
                if abs(b - beta) > 1e-9:
                    continue
                pts.append((phi, sigma_low(rec["sr"], rec["st"]), rec))
            pts.sort()
            if not pts:
                continue
            xs = np.array([p[0] for p in pts], float)
            ys = np.clip(np.array([p[1] for p in pts], float), 5e-8, None)
            yerr = []
            for _, _, rec in pts:
                i = int(np.argmin(np.abs(np.log10(rec["sr"]) - np.log10(1e-6))))
                yerr.append(float(rec["se"][i]) if rec["se"].size else 0.0)
            yerr = np.array(yerr, float)
            ax.plot(xs, ys, linestyle=ls, color=colr, linewidth=1.5, zorder=2)
            if N == 1000 and np.any(yerr > 0):
                ax.errorbar(
                    xs,
                    ys,
                    yerr=yerr,
                    fmt="none",
                    ecolor=colr,
                    elinewidth=0.9,
                    capsize=2,
                    zorder=z,
                )
            fill = "none" if face == "none" else colr
            ax.scatter(
                xs,
                ys,
                marker=mk,
                s=PS + ds,
                facecolors=fill,
                edgecolors=colr,
                linewidths=lw,
                zorder=z,
            )
            handles.append(
                Line2D(
                    [],
                    [],
                    linestyle=ls,
                    color=colr,
                    linewidth=1.5,
                    marker=mk,
                    markersize=8 if N < 27000 else 9,
                    markerfacecolor=fill,
                    markeredgecolor=colr,
                    markeredgewidth=1.2,
                    label=blab + rf", $N={N}$",
                )
            )

    ax.set_yscale("log")
    ax.set_ylim(1e-6, 3e-3)
    ax.set_xlim(0.67, 0.725)
    ax.set_xticks([0.67, 0.68, 0.69, 0.70, 0.71, 0.72])
    ticks(ax)
    ax.set_axisbelow(True)
    ax.set_xlabel(r"$\phi$", fontsize=FS + 2)
    ax.set_ylabel(r"$\langle\sigma_{xy}\rangle\,(\dot{\gamma}=10^{-6})$", fontsize=FS)
    ax.text(0.04, 0.96, r"$\alpha=0.5$", transform=ax.transAxes, ha="left", va="top", fontsize=LS)
    ax.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(0.99, 0.02),
        **{**LEG, "fontsize": LS - 4, "labelspacing": 0.12},
    )

    save(fig, os.path.join(SI, "figS7"))


def critical_beta(rows):
    """Log-midpoint of the last resolved and first unresolved β>1 at each α.

    States with a resolved yield stress at every β≤2 are omitted: the boundary
    lies above the simulated window.
    """
    als = sorted({round(r["alpha"], 2) for r in rows})
    bs = sorted({round(r["beta"], 2) for r in rows if r["beta"] > 1.0})
    lu = {(round(r["alpha"], 2), round(r["beta"], 2)): r["sigma_Y_raw"] for r in rows}
    out = []
    for a in als:
        glassy = [b for b in bs if np.isfinite(lu.get((a, b), np.nan))]
        fluid = [b for b in bs if not np.isfinite(lu.get((a, b), np.nan))]
        if not glassy or not fluid:
            continue
        blo, bhi = max(glassy), min(fluid)
        if bhi <= blo:
            continue
        out.append((a, blo, bhi, float(np.sqrt(blo * bhi))))
    return out


def figS8(rows):
    """Critical β(α) on the small-active branch, beside PDI(α, β)."""
    bands = critical_beta(rows)
    als_c = np.array([t[0] for t in bands])
    blo = np.array([t[1] for t in bands])
    bhi = np.array([t[2] for t in bands])
    bmid = np.array([t[3] for t in bands])

    aa = np.linspace(0.0, 1.0, 241)
    bb = np.logspace(np.log10(0.5), np.log10(2.0), 241)
    pmap = np.array([[pdi_phiL(a, b)[0] for a in aa] for b in bb])
    # Locus of maximum PDI at fixed β: α = β/(β+1), i.e. β = α/(1-α).
    a_ridge = np.linspace(1.0 / 3.0, 2.0 / 3.0, 400)
    b_ridge = a_ridge / (1.0 - a_ridge)
    pdi_b2 = np.array([pdi_phiL(a, 2.0)[0] for a in aa])
    pdi_color = "#8b1e3f"
    xticks = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(12.2, 5.55))
    fig.subplots_adjust(left=0.07, right=0.93, bottom=0.14, top=0.92, wspace=0.46)

    cf = axa.contourf(aa, bb, pmap, levels=28, cmap="YlOrRd")
    axa.plot(a_ridge, b_ridge, color="0.1", linestyle="--", linewidth=1.6, zorder=4)
    axa.vlines(als_c, blo, bhi, colors="k", linewidth=1.7, zorder=5)
    axa.plot(als_c, bmid, color="k", linewidth=1.05, zorder=5)
    axa.scatter(
        als_c,
        bmid,
        s=PS,
        facecolors="k",
        edgecolors="white",
        linewidths=0.9,
        zorder=6,
    )
    axa.set_yscale("log")
    axa.set_xlim(0.0, 1.0)
    axa.set_ylim(0.5, 2.0)
    axa.set_xlabel(r"$\alpha=N_a/N$", fontsize=FS)
    axa.set_ylabel(r"$\beta=R_p/R_a$", fontsize=FS)
    axa.set_xticks(xticks)
    axa.set_box_aspect(1)
    beta_axis(axa, "y")
    ticks(axa)
    axa.xaxis.set_minor_locator(AutoMinorLocator(2))
    axa.legend(
        handles=[
            Line2D([0], [0], color="0.1", linestyle="--", linewidth=1.6, label=r"$\max\,\mathrm{PDI}$"),
            Line2D(
                [0],
                [0],
                color="k",
                marker="o",
                markersize=7,
                markerfacecolor="k",
                markeredgecolor="white",
                linewidth=1.5,
                label=r"$\beta_c$",
            ),
        ],
        loc="upper left",
        **{**LEG, "fontsize": LS - 2, "handletextpad": 0.35, "labelspacing": 0.2},
    )
    label(axa, "a", dx=-0.18, dy=1.04)
    cb = fig.colorbar(cf, ax=axa, pad=0.02, shrink=0.82)
    cb.set_label(r"$\mathrm{PDI}$", fontsize=FS)
    cb.ax.yaxis.set_major_locator(FixedLocator([1.04, 1.08, 1.12, 1.16]))
    cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: rf"${v:.2f}$"))
    cb.ax.tick_params(labelsize=LS, direction="in")

    axb.axvline(2.0 / 3.0, color="0.45", linestyle=":", linewidth=1.15, zorder=1)
    axb.vlines(als_c, blo, bhi, colors="k", linewidth=1.15, zorder=3)
    axb.plot(als_c, bmid, color="k", linewidth=1.05, zorder=3)
    axb.scatter(
        als_c,
        bmid,
        s=PS,
        facecolors="k",
        edgecolors="k",
        linewidths=0.6,
        zorder=4,
    )
    axb.set_yscale("log")
    axb.set_xlim(0.0, 1.0)
    axb.set_ylim(1.28, 2.02)
    axb.set_xlabel(r"$\alpha=N_a/N$", fontsize=FS)
    axb.set_ylabel(r"$\beta_c$", fontsize=FS)
    axb.set_xticks(xticks)
    axb.set_box_aspect(1)
    axb.yaxis.set_major_locator(FixedLocator([1.4, 1.6, 1.8, 2.0]))
    axb.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: rf"${v:.1f}$"))
    axb.yaxis.set_minor_formatter(NullFormatter())
    ticks(axb)
    axb.xaxis.set_minor_locator(AutoMinorLocator(2))
    axb.text(0.73, 1.68, r"$\alpha=2/3$", fontsize=LS, color="0.2", ha="left", va="center")

    axb2 = axb.twinx()
    axb2.plot(aa, pdi_b2, color=pdi_color, linewidth=1.9, zorder=2)
    axb2.set_ylabel(r"$\mathrm{PDI}(\alpha,\,\beta=2)$", fontsize=FS, color=pdi_color)
    axb2.set_ylim(1.015, 1.185)
    axb2.yaxis.set_major_locator(FixedLocator([1.04, 1.08, 1.12, 1.16]))
    axb2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: rf"${v:.2f}$"))
    axb2.tick_params(axis="y", which="major", labelsize=LS, colors=pdi_color, direction="in", length=4)
    axb2.tick_params(axis="y", which="minor", length=0)
    axb2.spines["right"].set_color(pdi_color)
    axb.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color="k",
                marker="o",
                markersize=7,
                linewidth=1.5,
                label=r"$\beta_c(\alpha)$",
            ),
            Line2D([0], [0], color=pdi_color, linewidth=1.9, label=r"$\mathrm{PDI}(\alpha,\beta=2)$"),
        ],
        loc="upper left",
        **{**LEG, "handletextpad": 0.35, "labelspacing": 0.25},
    )
    label(axb, "b", dx=-0.20, dy=1.04)
    save(fig, os.path.join(SI, "figS8"))


def main():
    style(True)
    try:
        fig, ax = plt.subplots()
        ax.set_xlabel(r"$\alpha$")
        fig.canvas.draw()
        plt.close(fig)
    except Exception as exc:
        print("usetex unavailable, falling back:", exc)
        style(False)
    print("loading Fixed_phi ...")
    rows = collect_fixed_phi()
    print("loading protocols ...")
    sel = collect_protocol("active_passive")
    rnd = collect_protocol("random_activation")
    import sys
    want=sys.argv[1:] or ["S1","S3","S4","S5","S6"]
    if "S1" in want: figS1(rows)
    if "S3" in want: figS3()
    if "S4" in want: figS4(rows, sel)
    if "S5" in want: figS5()
    if "S6" in want: figS6()
    if "S2" in want: figS2()
    if "S7" in want: figS7()
    if "S8" in want: figS8(rows)
    print("done")


if __name__ == "__main__":
    main()
