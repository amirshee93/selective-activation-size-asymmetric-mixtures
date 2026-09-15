#!/usr/bin/env python3
"""Build the Nature Physics main + SI figure set from local CSVs."""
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
ROOT = os.path.abspath(os.path.join(HERE, ".."))
MAIN = os.path.join(HERE, "main")
SI = os.path.join(HERE, "SI")
os.makedirs(MAIN, exist_ok=True)
os.makedirs(SI, exist_ok=True)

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
    plt.rcParams["font.family"] = "Helvetica"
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
    ax.set_xlabel(r"$\sigma_{xy}$", fontsize=FS, labelpad=-5)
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


def nearest(rows, a, b):
    return min(rows, key=lambda r: abs(r["alpha"] - a) + abs(r["beta"] - b))


# ---------------------------------------------------------------------------
# Fig. 1
# ---------------------------------------------------------------------------
def fig1():
    dst_png = os.path.join(MAIN, "fig1.png")
    src_png = os.path.join(ROOT, "Main_Figures", "fig1.png")
    src_pdf = os.path.join(ROOT, "Main_Figures", "fig1.pdf")
    if os.path.isfile(src_png):
        shutil.copy(src_png, dst_png)
        print("wrote", dst_png)
    elif os.path.isfile(src_pdf):
        import subprocess

        magick = shutil.which("magick")
        if magick:
            subprocess.run(
                [magick, "-density", "300", src_pdf, "-quality", "100", dst_png],
                check=True,
            )
        else:
            subprocess.run(["sips", "-s", "format", "png", src_pdf, "--out", dst_png], check=True)
        print("wrote", dst_png)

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

    Slow = grid(rows, "sigma_low")[2]
    pairing = pair_map(bs_g)
    lu = {(r["alpha"], r["beta"]): r["sigma_low"] for r in rows}
    A = np.full_like(Slow, np.nan)
    for j, b in enumerate(bs_g):
        bp = pairing[float(b)]
        for i, a in enumerate(als_g):
            ac = min(als_g, key=lambda x: abs(x - (1.0 - a)))
            s, sp = lu.get((a, b)), lu.get((ac, bp))
            if s is None or sp is None:
                continue
            A[j, i] = np.log10((s + FLOOR) / (sp + FLOOR))
    Ap = A[:, mask]
    amax = np.nanmax(np.abs(Ap))
    axf.set_box_aspect(1)
    im2 = axf.pcolormesh(
        edges_lin(als_p),
        edges_log(bs_g),
        Ap,
        cmap="RdBu_r",
        norm=TwoSlopeNorm(0.0, vmin=-amax, vmax=amax),
        shading="flat",
    )
    axf.contour(als_p, bs_g, Ap, levels=[0.0], colors="k", linestyles="--", linewidths=1.2)
    axf.set_xlabel(r"$\alpha=N_a/N$", fontsize=FS + 2)
    axf.set_ylabel(r"$\beta=R_p/R_a$", fontsize=FS + 2)
    beta_axis(axf, "y")
    ticks(axf)
    alpha_axis(axf)
    label(axf, "f", dx=-0.2)
    axf.set_title(r"$\mathcal{A}$", fontsize=FS + 2)
    cb2 = fig.colorbar(im2, ax=axf, pad=0.02, shrink=0.8)
    cb2.ax.tick_params(labelsize=LS)
    save(fig, os.path.join(MAIN, "fig2"))


# ---------------------------------------------------------------------------
# Fig. 3
# ---------------------------------------------------------------------------
def fig3(sel, rnd):
    beta_show = 0.50
    pdf_s = os.path.join(ROOT, "Fixed_Pe", "shear_stress_pdfs", "active_passive", "data")
    pdf_r = os.path.join(ROOT, "Fixed_Pe", "shear_stress_pdfs", "random_activation", "data")
    dens = (
        (0.69, "D", "o", "-", "--", True),
        (0.68, "s", "s", "--", ":", False),
    )

    fig = plt.figure(figsize=(12, 3.85))
    axa = plt.subplot2grid((1, 3), (0, 0))
    axb = plt.subplot2grid((1, 3), (0, 1))
    axc = plt.subplot2grid((1, 3), (0, 2))
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.20, top=0.90, wspace=0.34)

    for phi, mk_s, mk_r, ls_s, ls_r, fill69 in dens:
        for folder, ls, color, mk, fill in (
            (pdf_s, ls_s, "crimson", mk_s, fill69),
            (pdf_r, ls_r, "black", mk_r, False),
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
    pdf_axes(axa, ymax=1.2e4)
    axa.set_xlim(1.2e-5, 1.1e-3)
    axa.set_ylim(1.0e2, 1.1e4)
    axa.text(
        0.97,
        0.97,
        rf"$\beta={beta_show:.2f}$",
        transform=axa.transAxes,
        ha="right",
        va="top",
        fontsize=LS,
    )
    label(axa, "a", dy=1.04)

    proxy_b, labs_b = [], []
    for phi, mk_s, mk_r, ls_s, ls_r, fill69 in dens:
        ss = min(sel, key=lambda r: abs(r["phi"] - phi) + abs(r["beta"] - beta_show))
        rr = min(rnd, key=lambda r: abs(r["phi"] - phi) + abs(r["beta"] - beta_show))
        for r, color, mk, ls, fill, name in (
            (ss, "crimson", mk_s, ls_s, fill69, r"selective"),
            (rr, "black", mk_r, ls_r, False, r"random"),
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
            overlay_hb(axb, r["sr"], r["st"], color, ls, max_rel=np.inf)
            proxy_b.append(
                Line2D(
                    [0],
                    [0],
                    color=color,
                    linestyle=ls,
                    marker=mk,
                    markerfacecolor=face,
                    markeredgecolor="k" if fill else color,
                    markersize=8,
                )
            )
            labs_b.append(rf"{name} ${phi:.2f}$")
    flow_axes(axb, xmin=7e-7, xmax=1.3e-2, ymin=6e-5, ymax=6e-3)
    axb.legend(
        proxy_b,
        labs_b,
        loc="upper left",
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
        (0.69, "D", "crimson", "crimson", "-"),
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
    axc.set_ylim(-2.6, 3.2)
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
def fig4(sel):
    fig = plt.figure(figsize=(12, 7))
    axa = plt.subplot2grid((2, 2), (0, 0))
    axb = plt.subplot2grid((2, 2), (0, 1))
    axc = plt.subplot2grid((2, 2), (1, 0))
    axd = plt.subplot2grid((2, 2), (1, 1))
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.10, top=0.90, wspace=0.32, hspace=0.36)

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
        ncol=6,
        **{**LEG, "fontsize": LS - 1, "title_fontsize": LS - 1},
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
    axb.text(0.668, 1.72, r"$\textbf{Fluid}$", fontsize=LS, ha="left", va="center", color="k")
    axb.text(0.714, 0.68, r"$\textbf{Glass}$", fontsize=LS, ha="center", va="center", color="w")
    axb.set_xlabel(r"$\phi$", fontsize=FS + 2)
    axb.set_ylabel(r"$\beta=R_p/R_a$", fontsize=FS + 2)
    beta_axis(axb, "y")
    ticks(axb)
    label(axb, "b", dx=-0.18, dy=1.05)
    axb.set_title(r"$\sigma_Y$", fontsize=FS + 2)
    cb = fig.colorbar(im, ax=axb, pad=0.02, shrink=0.85)
    cb.ax.tick_params(labelsize=LS)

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

    for mask, col, lab in [(beta < 0.99, "#c0392b", r"large active"), (beta > 1.01, "#2471a3", r"small active")]:
        fit = fit_side(mask)
        if fit is None:
            continue
        p, b, s, pars = fit
        phi0, c, A, delta = pars
        x = p - (phi0 + c * np.log(b) ** 2)
        g = x > 0
        axc.scatter(
            x[g],
            s[g],
            marker="o",
            edgecolors="k",
            facecolors=col,
            s=PS,
            linewidths=0.7,
            alpha=0.95,
            label=lab + rf" ($c={c:.2f}$)",
            zorder=3,
        )
        xx = np.logspace(np.log10(max(x[g].min(), 3e-4)), np.log10(x[g].max()), 60)
        axc.plot(xx, A * xx**delta, "-", color=col, linewidth=1.4)
    axc.set_xscale("log")
    axc.set_yscale("log")
    xmin, xmax = axc.get_xlim()
    axc.set_xlim(xmin, max(xmax, 5.5e-2))
    axc.set_xticks([1e-2, 5e-2])
    axc.set_xticklabels([r"$10^{-2}$", r"$5\times 10^{-2}$"], fontsize=LS)
    axc.xaxis.set_minor_locator(LogLocator(base=10.0, subs=range(2, 10), numticks=12))
    axc.xaxis.set_minor_formatter(NullFormatter())
    axc.set_xlabel(r"$\phi-\phi_G(\beta)$", fontsize=FS)
    axc.set_ylabel(r"$\sigma_Y$", fontsize=FS)
    axc.legend(loc="upper left", **{**LEG, "fontsize": LS - 1})
    ticks(axc)
    axc.set_axisbelow(True)
    label(axc, "c", dy=1.05)

    grouped = {True: [], False: []}
    for r in sel:
        if abs(r["phi"] - 0.69) > 1e-9:
            continue
        _, phi_L, _, large = pdi_phiL(0.5, r["beta"])
        grouped[large].append((phi_L, r["sigma_low"]))
    for large, col, mk, lab in (
        (True, "#c0392b", "o", r"large active"),
        (False, "#2471a3", "s", r"small active"),
    ):
        pts = sorted(grouped[large])
        if not pts:
            continue
        xs, ys = zip(*pts)
        axd.plot(xs, ys, color=col, linewidth=1.2, zorder=2)
        axd.scatter(
            xs,
            ys,
            marker=mk,
            edgecolors="k",
            facecolors=col,
            s=PS,
            linewidths=0.8,
            zorder=3,
            label=lab,
        )
    axd.set_yscale("log")
    axd.set_ylim(4e-5, 2.5e-3)
    axd.set_xlabel(r"$\phi_{\mathrm{L}}/\phi$  ($\alpha=0.5$)", fontsize=FS + 2)
    axd.set_ylabel(r"$\langle\sigma_{xy}\rangle(\dot\gamma=10^{-6})$", fontsize=FS + 2)
    axd.legend(loc="lower left", **{**LEG, "fontsize": LS - 1})
    ticks(axd)
    axd.set_axisbelow(True)
    label(axd, "d", dy=1.05)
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
    z_path = os.path.join(ROOT, "contact", "contact_metrics", "contact_metrics_seperate.csv")
    z_buckets = defaultdict(list)
    with open(z_path) as fh:
        for row in csv.DictReader(fh):
            z_buckets[(round(float(row["phi"]), 3), round(float(row["size_ratio"]), 3))].append(row)
    q_path = os.path.join(ROOT, "Fixed_Pe", "rdf", "rdf_analysis", "rdf_metrics.csv")
    q_buckets = defaultdict(list)
    with open(q_path) as fh:
        for row in csv.DictReader(fh):
            if abs(float(row["shear_rate"]) - 1e-5) > 1e-12:
                continue
            q_buckets[(round(float(row["phi"]), 3), round(float(row["size_ratio"]), 3))].append(row)
    load = ensemble_mean(
        os.path.join(SUPPORT, "fnr", "pair_metrics", "summary.csv"),
        ["load_large", "load_small"],
    )

    def recast_z(phi):
        pts = []
        for (p, b), items in z_buckets.items():
            if abs(p - phi) > 1e-9:
                continue
            za = np.mean([float(x["Z_active"]) for x in items])
            zp = np.mean([float(x["Z_passive"]) for x in items])
            zl, zs = (za, zp) if b < 1 else (zp, za)
            pts.append((b, zl, zs))
        return pts

    def recast_q(phi):
        pts = []
        for (p, b), items in q_buckets.items():
            if abs(p - phi) > 1e-9:
                continue
            qa = np.mean([float(x["Q6_active"]) for x in items])
            qp = np.mean([float(x["Q6_passive"]) for x in items])
            qL, qS = (qa, qp) if b < 1 else (qp, qa)
            pts.append((b, qL, qS))
        return pts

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
    axes[0, 0].set_yticks([2.5, 5.0, 7.5, 10.0])
    axes[1, 0].set_yticks([2.5, 5.0, 7.5, 10.0])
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
    axa.legend(loc="lower left", **LEG)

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
    axe.set_ylabel(r"$\eta(\dot\gamma=10^{-6})$", fontsize=FS)
    shade_beta(axe)
    axe.set_xlabel(r"$\beta=R_p/R_a$", fontsize=FS, labelpad=-2)
    beta_axis(axe, "x")
    ticks(axe)
    axe.set_axisbelow(True)
    axe.legend(loc="best", **LEG)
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
    axf.text(0.97, 0.90, r"$\phi=0.69$", transform=axf.transAxes, ha="right", va="top", fontsize=FS - 2)
    beta_axis(axf, "x")
    ticks(axf)
    axf.set_axisbelow(True)
    axf.legend(loc="upper center", ncol=2, **{**LEG, "fontsize": FS - 7})
    label(axf, "f", dy=1.04)
    save(fig, os.path.join(SI, "figS4"))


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
    fig1()
    fig2(rows)
    fig3(sel, rnd)
    fig4(sel)
    figS1(rows)
    figS2()
    figS3()
    figS4(rows, sel)
    print("done")


if __name__ == "__main__":
    main()
