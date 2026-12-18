"""Supplementary Fig. S1: |sigma_xy| fluctuation maps and their agreement with the Herschel-Bulkley classification.
Data: ROOT/Fixed_phi/shear_stress_pdfs/phi_nr_{a}_size_{b}_sr_1.0e-06.csv (KDE of |sigma_xy| pooled over 5 realizations;
moments via gen_r4.abs_pdf_moments, identical to the previous S1c,d) and ROOT/Fixed_phi/shear_stress/*.csv
(realization-mean flow curves + s.e., 5 realizations) for sigma_Y classification and <sigma_xy>(1e-6)."""
import json, numpy as np, matplotlib as mpl
mpl.use("Agg"); import matplotlib.pyplot as plt
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "common"))
import sidata as D; from sidata import G, S
from oldstyle import FS, LS, AS, C_LA, C_SA, INK, MUTE, logminor
skew, kurt = G.collect_abs_moments()
AL = [round(0.1 * i, 1) for i in range(1, 10)]
Sg = np.array([[skew[(a, b)] for a in AL] for b in D.BS]); Kg = np.array([[kurt[(a, b)] for a in AL] for b in D.BS])
rec = []
for a in AL:
    for b in D.BS:
        g, s, se = D.fixed_phi(a, b); res, sy, rel, _, _ = D.classify(g, s); lo, loe = D.low(g, s, se)
        rec.append(dict(a=a, b=b, res=res, low=lo, lowe=loe, S=skew[(a, b)], K=kurt[(a, b)]))
fig = plt.figure(figsize=(12, 4.3))
W = 0.19; axa = fig.add_axes([0.068, 0.16, W, 0.74]); axb = fig.add_axes([0.405, 0.16, W, 0.74]); axc = fig.add_axes([0.778, 0.16, 0.205, 0.74])
AA, BB = np.meshgrid(AL, D.BS)
for ax, Z, lab, let in ((axa, Sg, r"$\mathcal{S}_\sigma$", "a"), (axb, Kg, r"$\mathcal{K}_\sigma$", "b")):
    im = ax.pcolormesh(G.edges_lin(AL), G.edges_log(D.BS), Z, cmap="coolwarm", vmin=-0.2, vmax=1.2, shading="flat", rasterized=True)
    ax.contour(AA, BB, Z, levels=[0.5], colors="k", linestyles="--", linewidths=1.4)
    ax.set_yscale("log"); ax.set_yticks([0.5, 0.7, 1.0, 1.4, 2.0]); ax.set_yticklabels([r"$0.5$", r"$0.7$", r"$1.0$", r"$1.4$", r"$2.0$"])
    ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9]); ax.set_xticklabels([rf"${v:.1f}$" for v in (0.1, 0.3, 0.5, 0.7, 0.9)])
    ax.set_xlabel(r"$\alpha=N_a/N$", labelpad=1); ax.set_ylabel(r"$\beta=R_p/R_a$", labelpad=0)
    ax.text(0.66, 1.80, r"$\mathbf{Flow}$", fontsize=AS, ha="center", va="center")
    ax.text(0.30, 0.80, r"$\mathbf{Yield}$", fontsize=AS, ha="center", va="center")
    cax = fig.add_axes([ax.get_position().x1 + 0.008, 0.16, 0.012, 0.74])
    cb = fig.colorbar(im, cax=cax); cb.set_label(lab, fontsize=FS, labelpad=2); cb.ax.tick_params(labelsize=LS - 2, direction="in")
    S.letter(ax, let, dx=-0.30, dy=1.01)
# c: skewness vs low-shear stress
for r in rec:
    if r["b"] < 1: kw = dict(marker="o", mfc="none", mec=C_LA, ms=5, mew=0.9)
    elif r["res"]: kw = dict(marker="o", mfc=C_SA, mec=C_SA, ms=5, mew=0.9)
    else: kw = dict(marker="D", mfc="none", mec=C_SA, ms=5, mew=1.0)
    axc.errorbar(r["low"], r["S"], xerr=r["lowe"], ls="none", ecolor=kw["mec"], elinewidth=0.6, capsize=0, **kw)
axc.axhline(0.5, color=INK, ls="--", lw=1.1); axc.axvline(D.FLOOR, color=MUTE, ls=":", lw=1.1)
axc.set_xscale("log"); axc.set_xlim(1.5e-6, 2.5e-3); logminor(axc, "x"); axc.set_ylim(-0.25, 1.72); axc.set_yticks([0, 0.5, 1.0, 1.5])
axc.set_xlabel(r"$\langle\sigma_{xy}\rangle(\dot\gamma=10^{-6})$", labelpad=0); axc.set_ylabel(r"$\mathcal{S}_\sigma$", labelpad=0)
from matplotlib.lines import Line2D
H = [Line2D([], [], ls="none", marker="o", mfc="none", mec=C_LA, ms=6, label=r"large active"),
     Line2D([], [], ls="none", marker="o", mfc=C_SA, mec=C_SA, ms=6, label=r"small active, $\sigma_Y$"),
     Line2D([], [], ls="none", marker="D", mfc="none", mec=C_SA, ms=6, label=r"small active, no $\sigma_Y$")]
axc.legend(handles=H, loc="upper right", fontsize=LS - 3, handletextpad=0.1, borderaxespad=0.3)
S.letter(axc, "c", dx=-0.22, dy=1.01)
fig.savefig("figS1.png", dpi=600); fig.savefig("figS1.pdf")
# checks
Sv = np.array([r["S"] for r in rec]); Kv = np.array([r["K"] for r in rec]); R = np.array([r["res"] for r in rec])
chk = dict(n=len(rec), n_res=int(R.sum()), S_K_same=int(((Sv > 0.5) == (Kv > 0.5)).sum()),
           S_vs_HB_agree=int(((Sv < 0.5) == R).sum()),
           disagree=[(r["a"], r["b"], round(r["S"], 3), r["res"], float(r["low"])) for r in rec if (r["S"] < 0.5) != r["res"]],
           S_range_res=[float(Sv[R].min()), float(Sv[R].max())], S_range_unres=[float(Sv[~R].min()), float(Sv[~R].max())],
           S_unres_below_floor_median=float(np.median(Sv[(~R) & (np.array([r["low"] for r in rec]) < D.FLOOR)])))
json.dump(chk, open("figS1_checks.json", "w"), indent=1); print(json.dumps(chk, indent=1))
