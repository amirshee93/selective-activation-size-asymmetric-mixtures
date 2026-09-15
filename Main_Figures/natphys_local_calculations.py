#!/usr/bin/env python3
"""Local-only calculations for the selective-activation manuscript.

Uses CSVs already on this Mac under Varying_Size_Ratio/. No cluster dumps.
"""
from __future__ import annotations

import csv
import glob
import os
import re
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize, TwoSlopeNorm
from scipy.optimize import curve_fit, least_squares

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "natphys_local")
os.makedirs(OUT, exist_ok=True)

FLOOR = 1e-6
MIN_Y = 5e-5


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
    sigma_Y = float(popt[0])
    err = float(np.sqrt(np.diag(pcov))[0])
    if sigma_Y > 0 and np.isfinite(err) and err / sigma_Y < max_rel_error:
        return sigma_Y
    return np.nan


def load_flow_csv(path):
    with open(path) as fh:
        reader = csv.reader(fh)
        header = next(reader)
        i_sr = header.index("shear_rate") if "shear_rate" in header else header.index("gamma_dot")
        i_st = header.index("sigma_xy_mean") if "sigma_xy_mean" in header else header.index("shear_stress")
        sr, st = [], []
        for row in reader:
            if not row or row[0].startswith("#"):
                continue
            sr.append(float(row[i_sr]))
            st.append(float(row[i_st]))
    return np.array(sr), np.array(st)


def sigma_at_rate(sr, st, target=1e-6):
    sr, st = np.asarray(sr, float), np.asarray(st, float)
    if sr.size == 0:
        return np.nan
    i = int(np.argmin(np.abs(np.log10(sr) - np.log10(target))))
    return float(st[i])


def pdi_and_phiL(alpha, beta):
    """Four-species construction in the Methods."""
    ra = 1.0 / (alpha + (1.0 - alpha) * beta**3) ** (1.0 / 3.0)
    radii = np.array([ra, np.sqrt(2.0) * ra, beta * ra, np.sqrt(2.0) * beta * ra])
    frac = np.array([alpha / 2.0, alpha / 2.0, (1.0 - alpha) / 2.0, (1.0 - alpha) / 2.0])
    m1 = float(np.dot(frac, radii))
    m2 = float(np.dot(frac, radii**2))
    pdi = m2 / m1**2
    phi_a = alpha / (alpha + (1.0 - alpha) * beta**3)
    phi_p = 1.0 - phi_a
    if beta >= 1.0:
        phi_L = phi_p
        large_is_active = False
    else:
        phi_L = phi_a
        large_is_active = True
    return pdi, phi_L, phi_a, large_is_active


def nearest_pair_map(betas):
    betas = np.array(sorted(set(betas)))
    pairing = {}
    for b in betas:
        inv = 1.0 / b
        j = int(np.argmin(np.abs(betas - inv)))
        pairing[float(b)] = float(betas[j])
    return pairing


def collect_fixed_phi():
    pattern = os.path.join(ROOT, "Fixed_phi", "shear_stress", "shear_stress_nr_*.csv")
    rx = re.compile(r"shear_stress_nr_([0-9.]+)_beta_([0-9.]+)\.csv$")
    rows = []
    for path in glob.glob(pattern):
        m = rx.search(os.path.basename(path))
        if not m:
            continue
        alpha, beta = float(m.group(1)), float(m.group(2))
        sr, st = load_flow_csv(path)
        sy = fit_yield_stress(sr, st)
        s6 = sigma_at_rate(sr, st, 1e-6)
        pdi, phi_L, phi_a, large_act = pdi_and_phiL(alpha, beta)
        rows.append(
            dict(
                alpha=alpha,
                beta=beta,
                sigma_Y=sy if np.isfinite(sy) else FLOOR,
                sigma_Y_raw=sy,
                sigma_low=s6,
                pdi=pdi,
                phi_L=phi_L,
                phi_a=phi_a,
                large_is_active=large_act,
            )
        )
    return rows


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow({k: row[k] for k in fieldnames})


def style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 11,
            "axes.labelsize": 12,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
        }
    )


def grid_from_rows(rows, key):
    alphas = sorted({r["alpha"] for r in rows})
    betas = sorted({r["beta"] for r in rows})
    lookup = {(r["alpha"], r["beta"]): r[key] for r in rows}
    Z = np.full((len(betas), len(alphas)), np.nan)
    for j, b in enumerate(betas):
        for i, a in enumerate(alphas):
            Z[j, i] = lookup.get((a, b), np.nan)
    return np.array(alphas), np.array(betas), Z


def plot_swap_maps(rows):
    alphas, betas, Sy = grid_from_rows(rows, "sigma_Y")
    _, _, Slow = grid_from_rows(rows, "sigma_low")
    pairing = nearest_pair_map(betas)
    Amap = np.full_like(Slow, np.nan)
    lookup = {(r["alpha"], r["beta"]): r["sigma_low"] for r in rows}
    for j, b in enumerate(betas):
        bp = pairing[float(b)]
        for i, a in enumerate(alphas):
            s = lookup.get((a, b))
            sp = lookup.get((round(1.0 - a, 2) if abs(1.0 - a - round(1.0 - a, 2)) < 1e-9 else 1.0 - a, bp))
            # exact alpha complement on the grid
            a_comp = min(alphas, key=lambda x: abs(x - (1.0 - a)))
            sp = lookup.get((a_comp, bp))
            if s is None or sp is None or not np.isfinite(s) or not np.isfinite(sp):
                continue
            Amap[j, i] = np.log10((s + FLOOR) / (sp + FLOOR))

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), dpi=160, layout="constrained")
    ext = [alphas.min() - 0.05, alphas.max() + 0.05, betas.min() - 0.04, betas.max() + 0.04]

    ax = axes[0]
    im = ax.imshow(
        np.log10(np.clip(Sy, FLOOR, None)),
        origin="lower",
        aspect="auto",
        extent=ext,
        cmap="magma",
    )
    ax.set_xlabel(r"$\alpha=N_a/N$")
    ax.set_ylabel(r"$\beta=R_p/R_a$")
    ax.set_title(r"$\log_{10}\sigma_Y$ at $\phi=0.69$")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1]
    im = ax.imshow(
        np.log10(np.clip(Slow, FLOOR, None)),
        origin="lower",
        aspect="auto",
        extent=ext,
        cmap="magma",
    )
    ax.set_xlabel(r"$\alpha=N_a/N$")
    ax.set_ylabel(r"$\beta=R_p/R_a$")
    ax.set_title(r"$\log_{10}\langle\sigma_{xy}\rangle(\dot\gamma=10^{-6})$")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[2]
    vmax = np.nanmax(np.abs(Amap))
    vmax = 1.0 if not np.isfinite(vmax) or vmax < 0.2 else vmax
    im = ax.imshow(
        Amap,
        origin="lower",
        aspect="auto",
        extent=ext,
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax),
    )
    ax.set_xlabel(r"$\alpha=N_a/N$")
    ax.set_ylabel(r"$\beta=R_p/R_a$")
    ax.set_title(r"$\mathcal{A}=\log_{10}[\sigma(\alpha,\beta)/\sigma(1-\alpha,1/\beta)]$")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.savefig(os.path.join(OUT, "figA_swap_maps.png"))
    fig.savefig(os.path.join(OUT, "figA_swap_maps.pdf"))
    plt.close(fig)

    # Table-1 verification
    table = [
        (0.5, 0.5),
        (0.5, 2.0),
        (0.1, 0.5),
        (0.9, 2.0),
        (0.1, 2.0),
        (0.9, 0.5),
    ]
    lines = ["system_pair,alpha,beta,alpha_comp,beta_comp,sigma_low,sigma_low_comp,A,sigma_Y,sigma_Y_comp"]
    lookupY = {(r["alpha"], r["beta"]): r for r in rows}
    for a, b in table:
        r = lookupY.get((a, b))
        bp = pairing[b]
        a_comp = min(alphas, key=lambda x: abs(x - (1.0 - a)))
        rp = lookupY.get((a_comp, bp))
        if r and rp:
            A = np.log10((r["sigma_low"] + FLOOR) / (rp["sigma_low"] + FLOOR))
            lines.append(
                f"{a},{b},{a_comp},{bp},{r['sigma_low']:.6g},{rp['sigma_low']:.6g},{A:.4f},{r['sigma_Y']:.6g},{rp['sigma_Y']:.6g}"
            )
    with open(os.path.join(OUT, "table1_swap.csv"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return Amap, pairing


def plot_collapse_scalars(rows):
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.0), dpi=160, layout="constrained")
    for r in rows:
        color = "#c0392b" if r["large_is_active"] else "#2471a3"
        marker = "o" if r["large_is_active"] else "s"
        y = max(r["sigma_low"], FLOOR)
        for ax, x in zip(axes, (r["pdi"], r["phi_L"], r["phi_a"])):
            ax.scatter(x, y, c=color, marker=marker, s=18, alpha=0.75, edgecolors="none")
    axes[0].set_xlabel(r"PDI $=\langle R^2\rangle/\langle R\rangle^2$")
    axes[1].set_xlabel(r"$\phi_{\mathrm{L}}/\phi$ (large-particle volume share)")
    axes[2].set_xlabel(r"$\phi_{\mathrm{a}}/\phi$ (active volume share)")
    for ax in axes:
        ax.set_yscale("log")
        ax.set_ylabel(r"$\langle\sigma_{xy}\rangle(\dot\gamma=10^{-6})$")
    axes[0].scatter([], [], c="#c0392b", marker="o", label="large particles active ($\\beta<1$)")
    axes[0].scatter([], [], c="#2471a3", marker="s", label="small particles active ($\\beta>1$)")
    axes[0].legend(fontsize=8, frameon=False)
    axes[0].set_title("Does not collapse on PDI")
    axes[1].set_title("Does not collapse on $\\phi_L$")
    axes[2].set_title("Does not collapse on $\\phi_a$")
    fig.savefig(os.path.join(OUT, "figC_failed_collapse.png"))
    fig.savefig(os.path.join(OUT, "figC_failed_collapse.pdf"))
    plt.close(fig)


def collect_protocol_yields(subdir):
    pattern = os.path.join(ROOT, "Fixed_Pe", "shear_stress", subdir, "data", "shear_stress_phi_*.csv")
    rx = re.compile(r"shear_stress_phi_([0-9.]+)_beta_([0-9.]+)\.csv$")
    rows = []
    for path in glob.glob(pattern):
        m = rx.search(os.path.basename(path))
        if not m:
            continue
        phi, beta = float(m.group(1)), float(m.group(2))
        sr, st = load_flow_csv(path)
        rows.append(
            dict(
                phi=phi,
                beta=beta,
                sigma_Y=fit_yield_stress(sr, st),
                sigma_low=sigma_at_rate(sr, st, 1e-6),
            )
        )
    return rows


def plot_random_delta(sel, rnd):
    lookup_s = {(round(r["phi"], 3), round(r["beta"], 3)): r for r in sel}
    lookup_r = {(round(r["phi"], 3), round(r["beta"], 3)): r for r in rnd}
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0), dpi=160, layout="constrained")
    out_rows = []
    for ax, phi in zip(axes, (0.68, 0.69)):
        betas, dY, dS = [], [], []
        for (p, b), rr in sorted(lookup_r.items()):
            if abs(p - phi) > 1e-9:
                continue
            ss = lookup_s.get((p, b))
            if ss is None:
                continue
            ys = ss["sigma_low"] if np.isfinite(ss["sigma_low"]) else np.nan
            yr = rr["sigma_low"] if np.isfinite(rr["sigma_low"]) else np.nan
            if not (np.isfinite(ys) and np.isfinite(yr)):
                continue
            betas.append(b)
            dS.append(ys - yr)
            yY_s = ss["sigma_Y"] if np.isfinite(ss["sigma_Y"]) else FLOOR
            yY_r = rr["sigma_Y"] if np.isfinite(rr["sigma_Y"]) else FLOOR
            dY.append(yY_s - yY_r)
            out_rows.append(
                dict(phi=phi, beta=b, sigma_low_sel=ys, sigma_low_rand=yr, delta_low=ys - yr, sigma_Y_sel=yY_s, sigma_Y_rand=yY_r)
            )
        ax.axhline(0.0, color="0.5", lw=0.8)
        ax.plot(betas, dS, "o-", color="#6c3483", ms=6, label=r"$\Delta\langle\sigma_{xy}\rangle$")
        ax.set_xlabel(r"$\beta=R_p/R_a$")
        ax.set_ylabel(r"selective $-$ random")
        ax.set_title(fr"$\phi={phi:.2f}$, $\alpha=0.5$")
        ax.legend(frameon=False, fontsize=9)
    write_csv(
        os.path.join(OUT, "random_vs_selective.csv"),
        out_rows,
        ["phi", "beta", "sigma_low_sel", "sigma_low_rand", "delta_low", "sigma_Y_sel", "sigma_Y_rand"],
    )
    fig.savefig(os.path.join(OUT, "figD_random_delta.png"))
    fig.savefig(os.path.join(OUT, "figD_random_delta.pdf"))
    plt.close(fig)


def average_contact():
    path = os.path.join(ROOT, "contact", "contact_metrics", "contact_metrics_seperate.csv")
    buckets = defaultdict(list)
    with open(path) as fh:
        for row in csv.DictReader(fh):
            key = (round(float(row["phi"]), 3), round(float(row["size_ratio"]), 3))
            buckets[key].append(row)
    out = []
    for (phi, beta), items in buckets.items():
        def mean(col):
            return float(np.mean([float(x[col]) for x in items]))

        Za, Zp, Zap = mean("Z_active"), mean("Z_passive"), mean("Z_active_passive")
        if beta < 1.0:
            ZL, ZS = Za, Zp
        else:
            ZL, ZS = Zp, Za
        out.append(dict(phi=phi, beta=beta, Z_active=Za, Z_passive=Zp, Z_ap=Zap, Z_large=ZL, Z_small=ZS, n=len(items)))
    return out


def plot_contacts(contacts):
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0), dpi=160, layout="constrained")
    for ax, phi in zip(axes, (0.68, 0.69)):
        pts = sorted([c for c in contacts if abs(c["phi"] - phi) < 1e-9], key=lambda x: x["beta"])
        b = [c["beta"] for c in pts]
        ax.plot(b, [c["Z_large"] for c in pts], "o-", color="#c0392b", label=r"$Z_{\mathrm{L}}$")
        ax.plot(b, [c["Z_small"] for c in pts], "s--", color="#2471a3", label=r"$Z_{\mathrm{S}}$")
        ax.plot(b, [c["Z_ap"] for c in pts], "D:", color="0.35", label=r"$Z_{\mathrm{SL}}$")
        ax.axvline(1.0, color="0.6", lw=0.8)
        ax.set_xlabel(r"$\beta=R_p/R_a$")
        ax.set_ylabel("coordination")
        ax.set_title(fr"$\phi={phi:.2f}$, $\alpha=0.5$ (size-recast)")
        ax.legend(frameon=False, fontsize=9)
    fig.savefig(os.path.join(OUT, "figB_size_coordination.png"))
    fig.savefig(os.path.join(OUT, "figB_size_coordination.pdf"))
    plt.close(fig)

    # shear-resolved Z_large at phi=0.69
    path = os.path.join(
        ROOT,
        "Fixed_Pe",
        "contact_metrics",
        "contact_metrics_separate",
        "active_passive",
        "contact_metrics_overall_separate.csv",
    )
    fig, ax = plt.subplots(figsize=(5.6, 4.2), dpi=160, layout="constrained")
    want = {0.50, 0.96, 2.00}
    series = defaultdict(list)
    with open(path) as fh:
        for row in csv.DictReader(fh):
            phi = float(row["phi"])
            beta = round(float(row["size_ratio"]), 2)
            if abs(phi - 0.69) > 0.011 or beta not in want:
                continue
            shear = float(row["shear"])
            Za, Zp = float(row["Z_active"]), float(row["Z_passive"])
            ZL = Za if beta < 1 else Zp
            series[beta].append((10**shear, ZL))
    colors = {0.50: "#c0392b", 0.96: "0.2", 2.00: "#2471a3"}
    labels = {0.50: r"$\beta=0.50$ large active", 0.96: r"$\beta=0.96$", 2.00: r"$\beta=2.00$ small active"}
    for beta, pts in series.items():
        pts = sorted(pts)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=colors[beta], label=labels[beta])
    ax.set_xscale("log")
    ax.set_xlabel(r"$\dot\gamma$")
    ax.set_ylabel(r"$Z_{\mathrm{L}}$")
    ax.set_title(r"Large-particle coordination vs shear ($\phi=0.69$)")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(os.path.join(OUT, "figB2_ZL_vs_shear.png"))
    fig.savefig(os.path.join(OUT, "figB2_ZL_vs_shear.pdf"))
    plt.close(fig)


def plot_mixed_collapse(sel):
    phi = np.array([r["phi"] for r in sel])
    beta = np.array([r["beta"] for r in sel])
    sig = np.array([r["sigma_Y"] if np.isfinite(r["sigma_Y"]) else np.nan for r in sel])
    ok = np.isfinite(sig) & (sig > MIN_Y)
    phi, beta, sig = phi[ok], beta[ok], sig[ok]

    def fit_side(mask):
        p, b, s = phi[mask], beta[mask], sig[mask]
        if p.size < 8:
            return None

        def yhat(params):
            phi0, c, A, delta = params
            x = p - (phi0 + c * np.log(b) ** 2)
            y = np.full_like(s, np.nan)
            good = x > 0
            y[good] = A * x[good] ** delta
            return y

        def resid(params):
            y = yhat(params)
            r = np.empty(len(s))
            good = np.isfinite(y) & (y > 0)
            r[good] = np.log(s[good]) - np.log(y[good])
            r[~good] = 4.0
            return r

        sol = least_squares(resid, [0.685, 0.08, 0.05, 1.2], bounds=([0.62, 0.0, 1e-6, 0.3], [0.73, 1.5, 5, 4]), max_nfev=8000)
        return p, b, s, sol.x, yhat(sol.x)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), dpi=160, layout="constrained")
    summary = []
    for ax, mask, title in (
        (axes[0], beta < 0.99, r"large active ($\beta<1$)"),
        (axes[1], beta > 1.01, r"small active ($\beta>1$)"),
    ):
        fit = fit_side(mask)
        if fit is None:
            ax.set_title(title + " (too few points)")
            continue
        p, b, s, pars, y = fit
        phi0, c, A, delta = pars
        x = p - (phi0 + c * np.log(b) ** 2)
        good = (x > 0) & np.isfinite(y)
        ax.scatter(x[good], s[good], c=np.log10(b[good]), cmap="coolwarm", s=22)
        xx = np.logspace(np.log10(max(x[good].min(), 3e-4)), np.log10(x[good].max()), 80)
        ax.plot(xx, A * xx**delta, "k-", lw=1.4)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"$\phi-\phi_J(\beta)$")
        ax.set_ylabel(r"$\sigma_Y$")
        ax.set_title(title + fr"  $\phi_0$={phi0:.3f}, $c$={c:.3f}, $\Delta$={delta:.2f}")
        summary.append(f"{title}: phi0={phi0:.4f}, c={c:.4f}, A={A:.4g}, Delta={delta:.3f}, n={good.sum()}")
    with open(os.path.join(OUT, "mixed_collapse.txt"), "w") as fh:
        fh.write("\n".join(summary) + "\n")
    fig.savefig(os.path.join(OUT, "figE_mixed_collapse.png"))
    fig.savefig(os.path.join(OUT, "figE_mixed_collapse.pdf"))
    plt.close(fig)


def q6_summary():
    path = os.path.join(ROOT, "Fixed_Pe", "rdf", "rdf_analysis", "rdf_metrics.csv")
    buckets = defaultdict(list)
    with open(path) as fh:
        for row in csv.DictReader(fh):
            if abs(float(row["shear_rate"]) - 1e-5) > 1e-12:
                continue
            key = (round(float(row["phi"]), 3), round(float(row["size_ratio"]), 3))
            buckets[key].append(row)
    out = []
    for (phi, beta), items in buckets.items():
        qa = float(np.mean([float(x["Q6_active"]) for x in items]))
        qp = float(np.mean([float(x["Q6_passive"]) for x in items]))
        qL, qS = (qa, qp) if beta < 1 else (qp, qa)
        out.append(dict(phi=phi, beta=beta, Q6_large=qL, Q6_small=qS))
    write_csv(os.path.join(OUT, "q6_size_recast.csv"), out, ["phi", "beta", "Q6_large", "Q6_small"])
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0), dpi=160, layout="constrained")
    for ax, phi in zip(axes, (0.68, 0.69)):
        pts = sorted([r for r in out if abs(r["phi"] - phi) < 1e-9], key=lambda x: x["beta"])
        ax.plot([r["beta"] for r in pts], [r["Q6_large"] for r in pts], "o-", color="#c0392b", label=r"$Q_{6,\mathrm{L}}$")
        ax.plot([r["beta"] for r in pts], [r["Q6_small"] for r in pts], "s--", color="#2471a3", label=r"$Q_{6,\mathrm{S}}$")
        ax.axvline(1.0, color="0.6", lw=0.8)
        ax.set_xlabel(r"$\beta$")
        ax.set_ylabel(r"$Q_6$")
        ax.set_title(fr"$\phi={phi:.2f}$, $\dot\gamma=10^{-5}$")
        ax.legend(frameon=False, fontsize=9)
    fig.savefig(os.path.join(OUT, "figF_Q6.png"))
    fig.savefig(os.path.join(OUT, "figF_Q6.pdf"))
    plt.close(fig)


def write_summary(rows, contacts, sel, rnd, Amap):
    alphas = sorted({r["alpha"] for r in rows})
    betas = sorted({r["beta"] for r in rows})
    n_swap = int(np.isfinite(Amap).sum())
    a_abs = np.nanmean(np.abs(Amap))
    # Table 1 A values
    pairing = nearest_pair_map(betas)
    lookup = {(r["alpha"], r["beta"]): r for r in rows}
    tlines = []
    for a, b, name in [
        (0.5, 0.5, "I large-active"),
        (0.5, 2.0, "I small-active"),
        (0.1, 0.5, "II large-active"),
        (0.9, 2.0, "II small-active"),
        (0.1, 2.0, "III small-active sparse"),
        (0.9, 0.5, "III large-active majority"),
    ]:
        r = lookup[(a, b)]
        tlines.append(
            f"  {name:28s}  alpha={a:.1f} beta={b:.2f}  sigma_low={r['sigma_low']:.3e}  sigma_Y={r['sigma_Y']:.3e}"
        )

    # random delta extremes
    lookup_s = {(round(r["phi"], 3), round(r["beta"], 3)): r for r in sel}
    lookup_r = {(round(r["phi"], 3), round(r["beta"], 3)): r for r in rnd}
    d069 = []
    for b in (0.5, 0.96, 2.0):
        ss, rr = lookup_s.get((0.69, b)), lookup_r.get((0.69, b))
        if ss and rr:
            d069.append((b, ss["sigma_low"] - rr["sigma_low"], ss["sigma_low"], rr["sigma_low"]))

    text = []
    text.append("Local calculations from Varying_Size_Ratio (no VACC dumps)")
    text.append(f"Fixed_phi flow curves: {len(rows)}  (alpha grid {alphas[0]}–{alphas[-1]}, beta {betas[0]}–{betas[-1]})")
    text.append(f"Swap map finite cells: {n_swap}, mean |A| = {a_abs:.3f}")
    text.append("A = 0 would mean motility allocation does not matter at fixed size distribution.")
    text.append("")
    text.append("Table 1 state points (sigma_low at 1e-6):")
    text.extend(tlines)
    text.append("")
    text.append("Random vs selective at phi=0.69, alpha=0.5:")
    for b, d, ys, yr in d069:
        text.append(f"  beta={b:.2f}:  sel={ys:.3e}  rand={yr:.3e}  delta={d:.3e}")
    z68 = [c for c in contacts if abs(c["phi"] - 0.68) < 1e-9]
    z69 = [c for c in contacts if abs(c["phi"] - 0.69) < 1e-9]

    def Z_at(lst, b):
        pts = [c for c in lst if abs(c["beta"] - b) < 0.03]
        return pts[0] if pts else None

    text.append("")
    text.append("Size-recast coordination:")
    for phi, lst in ((0.68, z68), (0.69, z69)):
        for b in (0.5, 1.0, 2.0):
            c = Z_at(lst, b)
            if c:
                text.append(f"  phi={phi:.2f} beta={b:.1f}: Z_L={c['Z_large']:.2f}  Z_S={c['Z_small']:.2f}  Z_SL={c['Z_ap']:.2f}")
    path = os.path.join(OUT, "SUMMARY.txt")
    with open(path, "w") as fh:
        fh.write("\n".join(text) + "\n")
    print("\n".join(text))
    print(f"\nWrote {path}")


def main():
    style()
    rows = collect_fixed_phi()
    write_csv(
        os.path.join(OUT, "fixed_phi_yields.csv"),
        rows,
        ["alpha", "beta", "sigma_Y", "sigma_Y_raw", "sigma_low", "pdi", "phi_L", "phi_a", "large_is_active"],
    )
    Amap, _ = plot_swap_maps(rows)
    plot_collapse_scalars(rows)
    sel = collect_protocol_yields("active_passive")
    rnd = collect_protocol_yields("random_activation")
    plot_random_delta(sel, rnd)
    contacts = average_contact()
    write_csv(
        os.path.join(OUT, "contacts_size_recast.csv"),
        contacts,
        ["phi", "beta", "Z_active", "Z_passive", "Z_ap", "Z_large", "Z_small", "n"],
    )
    plot_contacts(contacts)
    plot_mixed_collapse(sel)
    q6_summary()
    write_summary(rows, contacts, sel, rnd, Amap)


if __name__ == "__main__":
    main()
