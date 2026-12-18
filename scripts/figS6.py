"""Supplementary Fig. S6: finite-size check, N=1000 vs 8000 vs 27000 (Pe=10), merging the previous S6 and S7.
Data: N=1000: ROOT/Fixed_phi/shear_stress (phi=0.69; 5 realizations, mean + s.e.) and ROOT/Fixed_Pe/shear_stress/active_passive/data
(alpha=0.5 density scan; 5 realizations, mean + s.e.). N=8000, 27000: FF/data/n{N}/shear_stress/shear_stress_nr_* (phi=0.69) and
FF/data/fnr/n{N}/shear_stress/shear_stress_phi_* (alpha=0.5 density scan); one realization each."""
import json, os, numpy as np, matplotlib as mpl
mpl.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "common"))
import sidata as D; from sidata import G, S
from oldstyle import FS, LS, AS, C_LA, C_SA, INK, MUTE, logminor
NS = {1000: dict(mk="o", c="0.15", mfc="none", ls="--", ms=6.5), 8000: dict(mk="s", c="#2a9d8f", mfc="#2a9d8f", ls="-", ms=5.5), 27000: dict(mk="D", c="#e76f51", mfc="#e76f51", ls="-.", ms=5.5)}
def fs(N, a, b):
    if N == 1000: return D.fixed_phi(a, b)
    return D.flow(f"{D.FF}/n{N}/shear_stress/shear_stress_nr_{a:.2f}_beta_{b:.2f}.csv")
def dens(N, phi, b):
    if N == 1000: return D.protocol("active_passive", phi, b)
    return D.flow(f"{D.FF}/fnr/n{N}/shear_stress/shear_stress_phi_{phi:.2f}_beta_{b:.2f}.csv")
def bx(ax):
    ax.axvspan(0.47, 1.0, color=S.SHADE_LA, alpha=0.45, lw=0, zorder=0); ax.axvspan(1.0, 2.1, color=S.SHADE_SA, alpha=0.45, lw=0, zorder=0); ax.axvline(1, color="0.45", lw=0.9, ls=":")
    ax.set_xscale("log"); ax.set_xlim(0.47, 2.1); ax.set_xticks([0.5, 0.7, 1, 1.4, 2]); ax.set_xticklabels([r"$0.5$", r"$0.7$", r"$1.0$", r"$1.4$", r"$2.0$"]); ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xlabel(r"$\beta=R_p/R_a$", labelpad=0)
def eb(ax, x, y, e, N, **kw):
    st = NS[N]; e = None if N != 1000 else e
    ax.errorbar(x, y, e, color=st["c"], ls=st["ls"], lw=1.1, marker=st["mk"], ms=st["ms"], mfc=st["mfc"], mec=st["c"], mew=1.0, capsize=1.6, elinewidth=0.8, **kw)
fig, axs = plt.subplots(3, 3, figsize=(12, 11)); fig.subplots_adjust(left=0.08, right=0.985, bottom=0.055, top=0.97, wspace=0.30, hspace=0.33)
chk = {"flow": {}, "low": {}, "dens": {}, "ratio": {}}
# a-c flow curves
for ax, b, let in zip(axs[0], (0.5, 0.96, 2.0), "abc"):
    for N in NS:
        g, s, se = fs(N, 0.5, b); res, sy, rel, k, n = D.classify(g, s)
        st = NS[N]
        ax.errorbar(g, s, None if N != 1000 else se, ls="none", marker=st["mk"], ms=st["ms"], mfc=st["mfc"], mec=st["c"], mew=1.0, ecolor=st["c"], capsize=1.6, elinewidth=0.8)
        if res:
            gg = np.logspace(-6, -2, 80); ax.plot(gg, sy + k * gg ** n, color=st["c"], ls=st["ls"], lw=1.1)
        else:
            ax.plot(g, s, color=st["c"], ls=":", lw=0.9)
        chk["flow"][f"{b}_{N}"] = dict(low=float(s[0]), sy=float(sy) if res else None, rel=float(rel))
    ax.axhline(D.FLOOR, color=MUTE, ls="--", lw=1.0)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(5e-7, 2e-2); ax.set_ylim(2e-6, 1e-2); logminor(ax)
    ax.set_xlabel(r"$\dot\gamma$", labelpad=0); ax.set_ylabel(r"$\langle\sigma_{xy}\rangle$", labelpad=0)
    ax.text(0.96, 0.05, rf"$\alpha=0.5,\ \beta={b:.2f}$", transform=ax.transAxes, ha="right", va="bottom", fontsize=AS)
    S.letter(ax, let, dx=-0.2, dy=1.01)
H = [Line2D([], [], color=NS[N]["c"], ls=NS[N]["ls"], marker=NS[N]["mk"], mfc=NS[N]["mfc"], mec=NS[N]["c"], ms=6, label=rf"$N={N}$") for N in NS]
axs[0, 0].legend(handles=H, loc="upper left", fontsize=LS - 3)
# d-f low-shear stress vs beta
for ax, a, let in zip(axs[1], (0.1, 0.5, 0.9), "def"):
    bx(ax)
    for N in NS:
        v = np.array([D.low(*fs(N, a, b)) for b in D.BS]); eb(ax, D.BS, v[:, 0], v[:, 1], N)
        chk["low"][f"{a}_{N}"] = {str(b): float(x) for b, x in zip(D.BS, v[:, 0])}
    ax.axhline(D.FLOOR, color=MUTE, ls="--", lw=1.0)
    ax.set_yscale("log"); ax.set_ylim(1e-6, 4e-3); logminor(ax, "y"); ax.set_ylabel(r"$\langle\sigma_{xy}\rangle(\dot\gamma=10^{-6})$", labelpad=0)
    ax.text(0.05, 0.05, rf"$\alpha={a}$", transform=ax.transAxes, ha="left", va="bottom", fontsize=AS + 1)
    S.letter(ax, let, dx=-0.2, dy=1.01)
# g,h density scans
PH = [round(p, 2) for p in np.arange(0.66, 0.725, 0.01)]
for ax, b, let, c0 in ((axs[2, 0], 0.5, "g", C_LA), (axs[2, 1], 2.0, "h", C_SA)):
    for N in NS:
        v = np.array([D.low(*dens(N, p, b)) for p in PH]); eb(ax, PH, v[:, 0], v[:, 1], N)
        chk["dens"][f"{b}_{N}"] = {str(p): float(x) for p, x in zip(PH, v[:, 0])}
    ax.axhline(D.FLOOR, color=MUTE, ls="--", lw=1.0)
    ax.set_yscale("log"); ax.set_ylim(1e-7, 5e-3); logminor(ax, "y"); ax.set_xlim(0.655, 0.725); ax.set_xticks([0.66, 0.68, 0.70, 0.72]); ax.set_xticklabels([r"$0.66$", r"$0.68$", r"$0.70$", r"$0.72$"])
    ax.set_xlabel(r"$\phi$", labelpad=0); ax.set_ylabel(r"$\langle\sigma_{xy}\rangle(\dot\gamma=10^{-6})$", labelpad=0)
    ax.text(0.05, 0.95, rf"$\alpha=0.5,\ \beta={b:.2f}$", transform=ax.transAxes, ha="left", va="top", fontsize=AS, color=c0)
    S.letter(ax, let, dx=-0.2, dy=1.01)
# i: conjugate ratios vs N at phi=0.69
ax = axs[2, 2]
SYS = (("I", (0.5, 0.5), (0.5, 2.0), "o"), ("II", (0.1, 0.5), (0.9, 2.0), "s"), ("III", (0.9, 0.5), (0.1, 2.0), "^"))
for name, la, sa, mk in SYS:
    r = []
    for N in NS:
        x = D.low(*fs(N, *la))[0]; y = D.low(*fs(N, *sa))[0]; r.append(x / y)
        chk["ratio"][f"{name}_{N}"] = dict(LA=float(x), SA=float(y), r=float(x / y), SA_below_floor=bool(y < D.FLOOR))
    ax.plot(list(NS), r, color=INK, lw=1.1, marker=mk, ms=7, mfc="white", mec=INK, label=rf"System {name}")
ax.axhline(1, color=MUTE, ls=":", lw=0.9)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(700, 4e4); ax.set_ylim(0.4, 2000)
ax.set_xticks([1000, 8000, 27000]); ax.set_xticklabels([r"$1000$", r"$8000$", r"$27000$"]); ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
ax.set_yticks([1, 10, 100, 1000]); ax.set_yticklabels([r"$1$", r"$10$", r"$100$", r"$1000$"])
ax.set_xlabel(r"$N$", labelpad=0); ax.set_ylabel(r"$\langle\sigma_{xy}\rangle_{\mathrm{LA}}/\langle\sigma_{xy}\rangle_{\mathrm{SA}}$", labelpad=0)
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.13), fontsize=LS - 3)
S.letter(ax, "i", dx=-0.2, dy=1.01)
fig.savefig("figS6.png", dpi=600); fig.savefig("figS6.pdf")
json.dump(chk, open("figS6_checks.json", "w"), indent=1)
print(json.dumps(chk["flow"], indent=0)); print(json.dumps(chk["ratio"], indent=0))
for b in (0.5, 2.0): print(b, {N: [round(chk["dens"][f"{b}_{N}"][str(p)], 7) for p in (0.67, 0.68, 0.69, 0.7, 0.71, 0.72)] for N in NS})
