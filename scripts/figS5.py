"""Supplementary Fig. S5: density and Peclet dependence of the conjugate asymmetry (selective activation, alpha=0.5).
Data: ROOT/Fixed_Pe/shear_stress/active_passive/data/shear_stress_phi_{phi}_beta_{b}.csv (N=1000, Pe=10, 5 realizations,
mean + s.e.); ROOT/Fixed_Pe/shear_stress_pdfs/active_passive/data (skewness contour, gen_r4.collect_skew_phi);
ROOT/Pe_Scan/flow_mean.csv (phi=0.69, Pe=8-12, 5 realizations, mean + s.e.); boot_S5.npz (boundary band)."""
import json, numpy as np, pandas as pd, matplotlib as mpl
mpl.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "common"))
import sidata as D, phig; from sidata import G, S
from oldstyle import FS, LS, AS, C_LA, C_SA, INK, MUTE, logminor
PHS = {0.67: ("*", "#264653"), 0.68: ("o", "#2a9d8f"), 0.69: ("s", "#e9c46a"), 0.70: ("D", "#f4a261"), 0.71: ("^", "#e76f51"), 0.72: ("h", "#6a4c93")}
PES = {8: ("o", "#1f77b4"), 9: ("s", "#6baed6"), 10: ("D", "#111111"), 11: ("^", "#fc9272"), 12: ("v", "#b2182b")}
def bx(ax):
    ax.axvspan(0.47, 1.0, color=S.SHADE_LA, alpha=0.45, lw=0, zorder=0); ax.axvspan(1.0, 2.1, color=S.SHADE_SA, alpha=0.45, lw=0, zorder=0); ax.axvline(1, color="0.45", lw=0.9, ls=":")
    ax.set_xscale("log"); ax.set_xlim(0.47, 2.1); ax.set_xticks([0.5, 0.7, 1, 1.4, 2]); ax.set_xticklabels([r"$0.5$", r"$0.7$", r"$1.0$", r"$1.4$", r"$2.0$"]); ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xlabel(r"$\beta=R_p/R_a$", labelpad=0)
fig = plt.figure(figsize=(12, 8.4))
Y1, Y2, H = 0.575, 0.075, 0.355
axa = fig.add_axes([0.075, Y1, 0.245, H]); axb = fig.add_axes([0.415, Y1, 0.20, H]); axc = fig.add_axes([0.80, Y1, 0.185, H])
axd = fig.add_axes([0.205, Y2, 0.27, H]); axe = fig.add_axes([0.6, Y2, 0.27, H])
chk = {}
# a
bx(axa)
for phi, (mk, c) in PHS.items():
    v = np.array([D.low(*D.protocol("active_passive", phi, b)) for b in D.BS])
    axa.errorbar(D.BS, v[:, 0], v[:, 1], color=c, lw=1.0, marker=mk, ms=6 if mk != "*" else 8, mfc=c, mec="k", mew=0.6, capsize=1.5, elinewidth=0.8, label=rf"${phi:.2f}$")
    chk[f"low_{phi}"] = dict(b05=float(v[0, 0]), b2=float(v[-1, 0]))
axa.axhline(D.FLOOR, color=MUTE, ls="--", lw=1.0)
axa.set_yscale("log"); axa.set_ylim(3e-6, 2e-2); logminor(axa, "y"); axa.set_ylabel(r"$\langle\sigma_{xy}\rangle(\dot\gamma=10^{-6})$", labelpad=0)
axa.legend(title=r"$\phi$", loc="upper center", ncol=3, fontsize=LS - 3, title_fontsize=LS - 3, columnspacing=0.5, handletextpad=0.1)
S.letter(axa, "a", dx=-0.22, dy=1.01)
# b
phis = [round(p, 2) for p in np.arange(0.66, 0.725, 0.01)]
Z = np.full((len(D.BS), len(phis)), np.nan); nres = 0
for j, b in enumerate(D.BS):
    for i, p in enumerate(phis):
        r, sy, rel, _, _ = D.classify(*D.protocol("active_passive", p, b)[:2])
        if r and sy > D.FLOOR: Z[j, i] = sy
cmap = plt.cm.magma_r.copy(); cmap.set_bad("white")
im = axb.pcolormesh(G.edges_lin(phis), G.edges_log(D.BS), np.ma.masked_invalid(Z), cmap=cmap, norm=LogNorm(vmin=1.5e-4, vmax=2.5e-3), shading="flat", rasterized=True)
sk = G.collect_skew_phi(); Sk = np.array([[sk.get((round(p, 3), round(b, 3)), np.nan) for p in phis] for b in D.BS])
PP, BB = np.meshgrid(phis, D.BS); axb.contour(PP, BB, Sk, levels=[0.5], colors="k", linestyles="--", linewidths=1.4)
bt = np.load(_os.path.join(D.ROOT, "boot_S5.npz")); axb.fill_betweenx(bt["beta"], bt["lo"], bt["hi"], color="#7fd3e6", alpha=0.6, lw=0); axb.plot(bt["phic0"], bt["beta"], color="#0a8fb0", lw=1.6)
axb.set_xlim(phis[0] - 0.005, phis[-1] + 0.005); axb.set_yscale("log"); axb.set_yticks([0.5, 0.7, 1.0, 1.4, 2.0]); axb.set_yticklabels([r"$0.5$", r"$0.7$", r"$1.0$", r"$1.4$", r"$2.0$"]); axb.yaxis.set_minor_locator(mpl.ticker.NullLocator())
axb.set_xticks([0.66, 0.68, 0.70, 0.72]); axb.set_xticklabels([r"$0.66$", r"$0.68$", r"$0.70$", r"$0.72$"])
axb.set_xlabel(r"$\phi$", labelpad=0); axb.set_ylabel(r"$\beta=R_p/R_a$", labelpad=0)
axb.text(0.664, 1.85, r"$\mathbf{Flow}$", fontsize=AS, ha="left", va="center"); axb.text(0.712, 0.72, r"$\mathbf{Yield}$", fontsize=AS, ha="center", va="center", color="w")
cax = fig.add_axes([0.622, Y1, 0.011, H]); cb = fig.colorbar(im, cax=cax); cax.set_title(r"$\sigma_Y$", fontsize=FS - 2, pad=4); cb.ax.tick_params(labelsize=LS - 3, direction="in", which="both")
S.letter(axb, "b", dx=-0.30, dy=1.01)
# c: per-branch descriptive collapse
X = phig.states()
for lo, c, mfc, lab in ((True, C_LA, "none", "large active"), (False, C_SA, C_SA, "small active")):
    pars, n = phig.fit_side(X, lo); phi0, cc, A, dd = pars
    P, Bt, Sy = X[X[:, 1] < 1].T if lo else X[X[:, 1] > 1].T
    x = P - (phi0 + cc * np.log(Bt) ** 2); g = x > 0
    axc.plot(x[g], Sy[g], ls="none", marker="o", ms=5, mfc=mfc, mec=c, mew=0.9)
    xx = np.logspace(np.log10(x[g].min()), np.log10(x[g].max()), 50); axc.plot(xx, A * xx ** dd, color=c, lw=1.3, label=lab + rf" ($c={cc:.3f}$)")
    chk[f"side_{lab}"] = dict(phi0=float(phi0), c=float(cc), B=float(A), zeta=float(dd), n=int(n), n_pos=int(g.sum()))
axc.set_xscale("log"); axc.set_yscale("log"); logminor(axc); axc.set_xlabel(r"$\phi-\phi_G(\beta)$", labelpad=0); axc.set_ylabel(r"$\sigma_Y$", labelpad=0)
axc.set_ylim(1.2e-4, 6e-3); axc.legend(loc="upper left", fontsize=LS - 3)
axc.set_yticks([2e-4, 5e-4, 1e-3, 2e-3]); axc.set_yticklabels([r"$2\times10^{-4}$", r"$5\times10^{-4}$", r"$10^{-3}$", r"$2\times10^{-3}$"], fontsize=LS - 2)
axc.set_xticks([5e-3, 1e-2, 2e-2, 5e-2]); axc.set_xticklabels([r"$0.005$", r"$0.01$", r"$0.02$", r"$0.05$"], fontsize=LS - 2); axc.set_ylabel(r"$\sigma_Y$", labelpad=2)
S.letter(axc, "c", dx=-0.36, dy=1.01)
# d: Pe sweep
pe = pd.read_csv(f"{D.ROOT}/Pe_Scan/flow_mean.csv"); pe["beta"] = pe.beta.round(2)
bx(axd)
for P, (mk, c) in PES.items():
    q = pe[(pe.Pe == P) & np.isclose(pe.shear_rate, 1e-6)].sort_values("beta")
    axd.errorbar(q.beta, q.sigma_xy_mean, q.sigma_xy_sem, color=c, lw=1.0, marker=mk, ms=5.5, mfc=c, mec="k", mew=0.5, capsize=1.5, elinewidth=0.8, label=rf"${P}$")
axd.axhline(D.FLOOR, color=MUTE, ls="--", lw=1.0)
axd.set_yscale("log"); axd.set_ylim(3e-6, 3e-2); logminor(axd, "y"); axd.set_ylabel(r"$\langle\sigma_{xy}\rangle(\dot\gamma=10^{-6})$", labelpad=0)
axd.legend(title=r"$\mathrm{Pe}$", loc="upper center", ncol=5, fontsize=LS - 3, title_fontsize=LS - 3, columnspacing=0.4, handletextpad=0.05)
S.letter(axd, "d", dx=-0.2, dy=1.01)
# e: ratio
chk["ratio"] = {}
for P, (mk, c) in PES.items():
    a = pe[(pe.Pe == P) & (pe.beta == 0.5)].sort_values("shear_rate"); b = pe[(pe.Pe == P) & (pe.beta == 2.0)].sort_values("shear_rate")
    r = a.sigma_xy_mean.values / b.sigma_xy_mean.values; e = r * np.hypot(a.sigma_xy_sem.values / a.sigma_xy_mean.values, b.sigma_xy_sem.values / b.sigma_xy_mean.values)
    axe.errorbar(a.shear_rate, r, e, color=c, lw=1.2, marker=mk, ms=6, mfc=c, mec="k", mew=0.5, capsize=1.8, elinewidth=0.8, label=rf"${P}$")
    chk["ratio"][P] = dict(r=[round(float(v), 3) for v in r], e=[round(float(v), 3) for v in e], b2_low=float(b.sigma_xy_mean.values[0]), b05_low=float(a.sigma_xy_mean.values[0]))
axe.axhline(1, color=MUTE, lw=0.9, ls=":")
axe.set_xscale("log"); axe.set_yscale("log"); axe.set_xlim(5e-7, 2e-2); axe.set_ylim(0.7, 60); logminor(axe, "x")
axe.set_yticks([1, 3, 10, 30]); axe.set_yticklabels([r"$1$", r"$3$", r"$10$", r"$30$"]); axe.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
axe.set_xlabel(r"$\dot\gamma$", labelpad=0); axe.set_ylabel(r"$\langle\sigma_{xy}\rangle_{\beta=0.5}/\langle\sigma_{xy}\rangle_{\beta=2}$", labelpad=0)
axe.legend(title=r"$\mathrm{Pe}$", loc="upper right", fontsize=LS - 3, title_fontsize=LS - 3, ncol=1)
S.letter(axe, "e", dx=-0.2, dy=1.01)
fig.savefig("figS5.png", dpi=600); fig.savefig("figS5.pdf")
chk["n_resolved_b"] = int(np.isfinite(Z).sum()); chk["n_cells_b"] = int(Z.size)
json.dump(chk, open("figS5_checks.json", "w"), indent=1); print(json.dumps(chk, indent=0)[:2500])
