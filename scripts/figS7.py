"""Supplementary Fig. S7: robustness of the yield-flow classification (resolution floor, fit tolerance, boundary, stress check).
Data: ROOT/Fixed_phi/shear_stress/*.csv (phi=0.69, N=1000, 5 realizations, mean + s.e.); ROOT/Fixed_Pe/shear_stress/active_passive/data
(alpha=0.5 density scan, 5 realizations); ROOT/Fixed_phi/partial_stress/partial_stress_phi_0.69_*.csv (stress recomputed from the
50 stored configurations per realization vs the stress-log mean, gdot=1e-6). sigma_Y via gen_r4.fit_hb (as Fig. 2c, ED Fig. 1)."""
import json, glob, numpy as np, pandas as pd, matplotlib as mpl
mpl.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "common"))
import sidata as D; from sidata import G, S
from oldstyle import FS, LS, AS, C_LA, C_SA, INK, MUTE, C_PAS, logminor
AL = [round(0.1 * i, 1) for i in range(1, 10)]
FIT = {}
for a in D.ALS:
    for b in D.BS:
        g, s, se = D.fixed_phi(a, b); sy, k, n, rel, ok = G.fit_hb(g, s); FIT[(a, b)] = dict(sy=sy, rel=rel, ok=ok, low=s[0], se=se[0])
def resolved(a, b, tol=0.25, floor=D.FLOOR):
    f = FIT[(a, b)]; return bool(f["ok"] and f["sy"] > 0 and np.isfinite(f["rel"]) and f["rel"] < tol and f["sy"] > floor)
def bc(a, **kw):
    hi = [b for b in D.BS if b > 1]; gl = [b for b in hi if resolved(a, b, **kw)]; fl = [b for b in hi if not resolved(a, b, **kw)]
    if not gl or not fl: return None
    lo_, hi_ = max(gl), min(fl)
    if hi_ <= lo_:  # re-entrant: last resolved before the first unresolved
        hi_ = min(fl); lo_ = max([b for b in gl if b < hi_]) if any(b < hi_ for b in gl) else None
        if lo_ is None: return None
    return lo_, hi_, float(np.sqrt(lo_ * hi_))
fig, axs = plt.subplots(2, 2, figsize=(12, 8.4)); fig.subplots_adjust(left=0.085, right=0.985, bottom=0.075, top=0.96, wspace=0.48, hspace=0.30)
chk = {}
# a: realization s.e. vs mean at gdot=1e-6
ax = axs[0, 0]
x = np.array([FIT[(a, b)]["low"] for a in D.ALS for b in D.BS]); y = np.array([FIT[(a, b)]["se"] for a in D.ALS for b in D.BS])
la = np.array([b < 1 for a in D.ALS for b in D.BS]); hom = np.array([a in (0.0, 1.0) for a in D.ALS for b in D.BS])
xs, ys = [], []
for phi in [round(p, 2) for p in np.arange(0.62, 0.725, 0.01)]:
    for b in D.BS:
        g, s, se = D.protocol("active_passive", phi, b); xs.append(s[0]); ys.append(se[0])
xs, ys = np.array(xs), np.array(ys)
ax.plot(xs, ys, ls="none", marker="^", ms=4, mfc="none", mec="0.55", mew=0.7, label=r"$\alpha=0.5$, $\phi=0.62$--$0.72$")
ax.plot(x[la & ~hom], y[la & ~hom], ls="none", marker="o", ms=5, mfc="none", mec=C_LA, mew=0.9, label="large active")
ax.plot(x[~la & ~hom], y[~la & ~hom], ls="none", marker="o", ms=5, mfc=C_SA, mec=C_SA, mew=0.9, label="small active")
ax.plot(x[hom], y[hom], ls="none", marker="s", ms=4.5, mfc="none", mec=INK, mew=0.8, label=r"$\alpha=0,1$")
ax.axhline(D.FLOOR, color=MUTE, ls="--", lw=1.0); ax.axvline(D.FLOOR, color=MUTE, ls="--", lw=1.0)
xx = np.array([1e-7, 1e-2]); ax.plot(xx, xx, color=MUTE, ls=":", lw=0.9)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(3e-7, 4e-3); ax.set_ylim(3e-8, 2e-4); logminor(ax)
ax.set_xlabel(r"$\langle\sigma_{xy}\rangle(\dot\gamma=10^{-6})$", labelpad=0); ax.set_ylabel(r"s.e. over realizations", labelpad=0)
ax.legend(loc="upper left", fontsize=LS - 3)
S.letter(ax, "a", dx=-0.16, dy=1.01)
chk["se_grid"] = dict(max=float(y.max()), median=float(np.median(y)), p95=float(np.percentile(y, 95)), max_density=float(ys.max()), median_density=float(np.median(ys)))
# b: number of states without a resolved sigma_Y vs floor multiplier and fit tolerance
ax = axs[0, 1]
mult = np.logspace(np.log10(1 / 3), 1, 41)
TOL = {0.15: ("v", "#1f77b4", "-"), 0.25: ("o", INK, "-"), 0.35: ("s", "#2a9d8f", "--"), 0.50: ("D", "#e76f51", "-")}
chk["counts"] = {}
for tol, (mk, c, lsty) in TOL.items():
    cnt = [sum(not resolved(a, b, tol=tol, floor=m * D.FLOOR) for a in AL for b in D.BS) for m in mult]
    ax.plot(mult, cnt, color=c, lw=2.2 if tol == 0.25 else 1.3, ls=lsty, marker=mk, ms=5 if tol == 0.25 else 4.5, markevery=(0 if tol == 0.25 else 2, 4), zorder=3 if tol == 0.35 else 2, mfc=c if tol == 0.25 else "white", mec=c, label=rf"${int(tol * 100)}\%$")
    chk["counts"][str(tol)] = dict(zip([round(float(m), 3) for m in mult[::4]], cnt[::4])) | {"min": int(min(cnt)), "max": int(max(cnt))}
ax.axvline(1, color=MUTE, ls=":", lw=0.9); ax.axvspan(1 / 3, 3, color="0.85", alpha=0.5, lw=0, zorder=0)
ax.set_xscale("log"); ax.set_xlim(0.3, 11); ax.set_xticks([1 / 3, 1, 3, 10]); ax.set_xticklabels([r"$1/3$", r"$1$", r"$3$", r"$10$"]); ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
ax.set_ylim(15, 75); ax.set_xlabel(r"floor$\,/\,5\times10^{-5}$", labelpad=0); ax.set_ylabel(r"states without resolved $\sigma_Y$", labelpad=1)
ax.legend(title="fit tolerance", loc="upper left", fontsize=LS - 3, title_fontsize=LS - 3, ncol=2, columnspacing=0.6)
S.letter(ax, "b", dx=-0.16, dy=1.01)
# c: beta_c(alpha) under the variants + PDI(alpha, beta=2)
ax = axs[1, 0]
VAR = (("baseline", dict(), "o", INK, 0.0), (r"floor $\times3$", dict(floor=3 * D.FLOOR), "^", "#e76f51", -0.022), (r"floor $\times1/3$", dict(floor=D.FLOOR / 3), "v", "#1f77b4", 0.022),
       (r"tolerance $15\%$", dict(tol=0.15), "s", "#6a4c93", -0.011), (r"tolerance $50\%$", dict(tol=0.5), "D", "#2a9d8f", 0.011))
chk["beta_c"] = {}
for lab, kw, mk, c, dx in VAR:
    pts = [(a, bc(a, **kw)) for a in AL]; pts = [(a, r) for a, r in pts if r]
    A = np.array([a for a, _ in pts]) + dx; M = np.array([r[2] for _, r in pts]); lo = M - np.array([r[0] for _, r in pts]); hi = np.array([r[1] for _, r in pts]) - M
    ax.errorbar(A, M, yerr=[lo, hi], ls="-" if lab == "baseline" else "none", color=c, lw=1.2, marker=mk, ms=6.5 if lab == "baseline" else 5, mfc=c if lab == "baseline" else "white", mec=c, capsize=2, elinewidth=1.0, label=lab, zorder=3 if lab == "baseline" else 2)
    chk["beta_c"][lab] = {str(a): r for a, r in pts}
ax.set_xlim(0.0, 1.0); ax.set_ylim(1.12, 2.1); ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9]); ax.set_xticklabels([rf"${v:.1f}$" for v in (0.1, 0.3, 0.5, 0.7, 0.9)])
ax.set_xlabel(r"$\alpha=N_a/N$", labelpad=0); ax.set_ylabel(r"$\beta_c$", labelpad=1)
ax.legend(loc="upper left", fontsize=LS - 4, ncol=2, columnspacing=0.6)
ax2 = ax.twinx(); aa = np.linspace(0, 1, 201); ax2.plot(aa, [D.pdi_phiL(v, 2.0)[0] for v in aa], color="#7b1e3a", lw=1.3, zorder=1)
ax2.axvline(2 / 3, color=MUTE, ls=":", lw=0.9); ax2.set_ylim(1.0, 1.25); ax2.set_ylabel(r"$\mathrm{PDI}(\alpha,\beta=2)$", color="#7b1e3a", labelpad=2)
ax2.tick_params(axis="y", colors="#7b1e3a", direction="in", labelsize=LS); ax.tick_params(axis="y", right=False, which="both")
ax2.text(2 / 3 + 0.01, 1.243, r"$\alpha=2/3$", fontsize=AS - 1, color=MUTE, va="top")
S.letter(ax, "c", dx=-0.16, dy=1.01)
# d: recomputed vs logged stress
ax = axs[1, 1]
fs = [f for f in glob.glob(f"{D.ROOT}/Fixed_phi/partial_stress/partial_stress_phi_0.69_*.csv")]
R = []
for f in fs:
    r = pd.read_csv(f).iloc[0]; R.append((abs(r.logged_mean), abs(r.sigma_tot - r.logged_mean), r.SEM_logged, abs(r.sigma_a + r.sigma_p - r.sigma_tot) / abs(r.sigma_tot)))
R = np.array(R)
ax.plot(R[:, 0], R[:, 2], ls="none", marker="_", ms=6, mec="0.6", mew=1.0, label=r"s.e. of stress-log mean")
ax.plot(R[:, 0], R[:, 1], ls="none", marker="o", ms=4.5, mfc="none", mec=INK, mew=0.8, label=r"$|\sigma^{\mathrm{conf}}_{xy}-\sigma^{\mathrm{log}}_{xy}|$")
ax.plot(xx, 0.01 * xx, color=MUTE, ls=":", lw=0.9, label=r"$1\%$ of $|\sigma^{\mathrm{log}}_{xy}|$")
ax.axvline(D.FLOOR, color=MUTE, ls="--", lw=1.0)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(3e-7, 4e-3); ax.set_ylim(1e-9, 2e-3); logminor(ax)
ax.set_xlabel(r"$|\sigma^{\mathrm{log}}_{xy}|(\dot\gamma=10^{-6})$", labelpad=0); ax.set_ylabel(r"stress difference", labelpad=0)
ax.legend(loc="upper left", fontsize=LS - 3)
S.letter(ax, "d", dx=-0.16, dy=1.01)
fig.savefig("figS7.png", dpi=600); fig.savefig("figS7.pdf")
chk["stress_check"] = dict(n=len(R), median_rel=float(np.median(R[:, 1] / R[:, 0])), median_rel_above_floor=float(np.median((R[:, 1] / R[:, 0])[R[:, 0] > D.FLOOR])),
                           frac_within_se=float(np.mean(R[:, 1] < R[:, 2])), max_abs=float(R[:, 1].max()), max_closure=float(R[:, 3].max()))
chk["min_resolved_sy"] = float(min(FIT[(a, b)]["sy"] for a in AL for b in D.BS if resolved(a, b)))
chk["min_resolved_sy_SA"] = float(min(FIT[(a, b)]["sy"] for a in AL for b in D.BS if b > 1 and resolved(a, b)))
json.dump(chk, open("figS7_checks.json", "w"), indent=1, default=str); print(json.dumps(chk, indent=0, default=str)[:4000])
