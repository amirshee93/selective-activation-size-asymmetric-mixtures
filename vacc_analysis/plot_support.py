#!/usr/bin/env python3
"""Figures from the new supporting analyses (MSD, D2min, contacts, viscosity, RDF)."""
from __future__ import annotations

import csv
import glob
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(HERE, "cluster_data")
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

FS, LS, PS = 18, 14, 45
PHI_COL = {0.68: "#2a9d8f", 0.69: "#e76f51", 0.70: "#264653"}


def style():
    plt.rcParams["text.usetex"] = False
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Helvetica", "Arial", "DejaVu Sans"]
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    plt.rcParams["xtick.direction"] = "in"
    plt.rcParams["ytick.direction"] = "in"


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path + ".pdf", dpi=600, bbox_inches="tight")
    fig.savefig(path + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def load_rows(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def ensemble(rows, keys, phi=None):
    groups = defaultdict(list)
    for r in rows:
        p = round(float(r["phi"]), 3)
        b = round(float(r["beta"]), 3)
        if phi is not None and abs(p - phi) > 1e-9:
            continue
        groups[(p, b)].append(r)
    out = []
    for (p, b), items in sorted(groups.items()):
        rec = {"phi": p, "beta": b, "n": len(items)}
        for k in keys:
            v = np.array([float(x[k]) for x in items if x.get(k) not in ("", "nan")], float)
            v = v[np.isfinite(v)]
            rec[k] = float(np.mean(v)) if len(v) else np.nan
            rec[k + "_sem"] = float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0
        out.append(rec)
    return out


def beta_axis(ax):
    ax.set_xscale("log")
    ax.set_xlim(0.48, 2.1)
    ticks = [0.5, 0.7, 1.0, 1.4, 2.0]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:.1f}" for t in ticks], fontsize=LS)
    ax.axvline(1.0, color="0.6", ls=":", lw=0.8)
    ax.tick_params(labelsize=LS)


def panel(ax, s):
    ax.text(-0.12, 1.05, s, transform=ax.transAxes, fontsize=FS, fontweight="bold")


def plot_msd():
    sel = ensemble(
        load_rows(os.path.join(DATA, "fnr", "species_dynamics", "summary.csv")),
        ["msd_small", "msd_large", "d2min_small", "d2min_large"],
    )
    rnd = ensemble(
        load_rows(os.path.join(DATA, "rand", "species_dynamics", "summary.csv")),
        ["msd_small", "msd_large", "d2min_small", "d2min_large"],
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.18, top=0.90, wspace=0.32)
    for ax, key_s, key_l, ylab in (
        (axes[0], "msd_small", "msd_large", r"nonaffine MSD"),
        (axes[1], "d2min_small", "d2min_large", r"$D^2_{\min}$"),
    ):
        for phi, col in PHI_COL.items():
            pts = [r for r in sel if abs(r["phi"] - phi) < 1e-9]
            if not pts:
                continue
            b = np.array([r["beta"] for r in pts])
            ax.errorbar(b, [r[key_s] for r in pts], yerr=[r[key_s + "_sem"] for r in pts],
                        fmt="o-", color=col, ms=6, lw=1.1, label=rf"sel $\phi={phi:.2f}$ small")
            ax.errorbar(b, [r[key_l] for r in pts], yerr=[r[key_l + "_sem"] for r in pts],
                        fmt="s--", color=col, ms=6, lw=1.1, mfc="none", label=rf"sel $\phi={phi:.2f}$ large")
        pts = [r for r in rnd if abs(r["phi"] - 0.69) < 1e-9]
        if pts:
            b = np.array([r["beta"] for r in pts])
            ax.plot(b, [r[key_s] for r in pts], "k:", lw=1.4, label=r"rand $\phi=0.69$ small")
            ax.plot(b, [r[key_l] for r in pts], color="0.35", ls="-.", lw=1.4, label=r"rand $\phi=0.69$ large")
        ax.set_xlabel(r"$\beta=R_p/R_a$", fontsize=FS)
        ax.set_ylabel(ylab, fontsize=FS)
        ax.set_yscale("log")
        beta_axis(ax)
        ax.legend(fontsize=7, frameon=False, ncol=1, loc="best")
    panel(axes[0], "a")
    panel(axes[1], "b")
    save(fig, "dynamics_msd_d2min")


def plot_contacts():
    sel = ensemble(
        load_rows(os.path.join(DATA, "fnr", "pair_metrics", "summary.csv")),
        ["Z_large", "Z_small", "load_large", "load_small", "f_ll", "f_ss", "f_ls"],
    )
    rnd = ensemble(
        load_rows(os.path.join(DATA, "rand", "pair_metrics", "summary.csv")),
        ["Z_large", "Z_small", "load_large", "load_small"],
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.18, top=0.90, wspace=0.32)
    for ax, kL, kS, ylab in (
        (axes[0], "Z_large", "Z_small", r"$Z$"),
        (axes[1], "load_large", "load_small", r"mean contact load"),
    ):
        for phi, col in ((0.68, PHI_COL[0.68]), (0.69, PHI_COL[0.69])):
            pts = [r for r in sel if abs(r["phi"] - phi) < 1e-9]
            b = np.array([r["beta"] for r in pts])
            ax.errorbar(b, [r[kL] for r in pts], yerr=[r[kL + "_sem"] for r in pts],
                        fmt="s-", color=col, ms=6, lw=1.1, label=rf"$\phi={phi:.2f}$ large")
            ax.errorbar(b, [r[kS] for r in pts], yerr=[r[kS + "_sem"] for r in pts],
                        fmt="o--", color=col, ms=6, lw=1.1, mfc="none", label=rf"$\phi={phi:.2f}$ small")
        pts = [r for r in rnd if abs(r["phi"] - 0.69) < 1e-9]
        if pts:
            b = np.array([r["beta"] for r in pts])
            ax.plot(b, [r[kL] for r in pts], "k:", lw=1.3, label=r"rand large")
            ax.plot(b, [r[kS] for r in pts], color="0.4", ls="-.", lw=1.3, label=r"rand small")
        ax.set_xlabel(r"$\beta=R_p/R_a$", fontsize=FS)
        ax.set_ylabel(ylab, fontsize=FS)
        beta_axis(ax)
        ax.legend(fontsize=8, frameon=False, loc="best")
    panel(axes[0], "a")
    panel(axes[1], "b")
    save(fig, "contacts_Z_load")


def plot_viscosity():
    rows = load_rows(os.path.join(DATA, "fnr", "hb", "hb_full.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.18, top=0.90, wspace=0.32)
    for phi, col in PHI_COL.items():
        pts = [r for r in rows if abs(float(r["phi"]) - phi) < 1e-9]
        pts = sorted(pts, key=lambda r: float(r["beta"]))
        b = np.array([float(r["beta"]) for r in pts])
        eta = np.array([float(r["eta_low"]) for r in pts])
        n = np.array([float(r["n"]) for r in pts])
        axes[0].plot(b, eta, "o-", color=col, ms=6, lw=1.1, label=rf"$\phi={phi:.2f}$")
        axes[1].plot(b, n, "s-", color=col, ms=6, lw=1.1, label=rf"$\phi={phi:.2f}$")
    axes[0].set_yscale("log")
    axes[0].set_ylabel(r"$\eta(\dot\gamma=10^{-6})$", fontsize=FS)
    axes[1].set_ylabel(r"Herschel–Bulkley $n$", fontsize=FS)
    axes[1].set_ylim(0.2, 0.9)
    for i, ax in enumerate(axes):
        ax.set_xlabel(r"$\beta=R_p/R_a$", fontsize=FS)
        beta_axis(ax)
        ax.legend(fontsize=10, frameon=False)
        panel(ax, "ab"[i])
    save(fig, "viscosity_hb_n")


def plot_rdf():
    rdf_dir = os.path.join(DATA, "fnr", "pair_metrics", "rdf")
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.16, top=0.92)
    specs = [
        ("g_phi0.69_a0.50_b0.50_s-6.csv", "g_ll", r"large–large, $\beta=0.50$", "#e76f51", "-"),
        ("g_phi0.69_a0.50_b2.00_s-6.csv", "g_ss", r"small–small, $\beta=2.00$", "#2a9d8f", "--"),
        ("g_phi0.69_a0.50_b0.50_s-6.csv", "g_ss", r"small–small, $\beta=0.50$", "#e76f51", ":"),
        ("g_phi0.69_a0.50_b2.00_s-6.csv", "g_ll", r"large–large, $\beta=2.00$", "#2a9d8f", "-."),
    ]
    for fn, col, lab, color, ls in specs:
        path = os.path.join(rdf_dir, fn)
        if not os.path.isfile(path):
            print("missing", path)
            continue
        d = np.genfromtxt(path, delimiter=",", names=True)
        ax.plot(d["r"], d[col], ls, color=color, lw=1.6, label=lab)
    ax.set_xlim(0, 3.0)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(r"$r$", fontsize=FS)
    ax.set_ylabel(r"$g(r)$", fontsize=FS)
    ax.tick_params(labelsize=LS)
    ax.legend(fontsize=9, frameon=False)
    ax.set_title(r"$\phi=0.69$, $\alpha=0.5$ (size-matched swap)", fontsize=LS)
    save(fig, "rdf_size_matched")


def main():
    style()
    plot_msd()
    plot_contacts()
    plot_viscosity()
    plot_rdf()
    print("support figures done")


if __name__ == "__main__":
    main()
