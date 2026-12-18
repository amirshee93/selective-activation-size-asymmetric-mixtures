"""Supplementary Fig. S4: composition variables do not organize the low-shear stress; nonaffine rearrangements.
Data: ROOT/Fixed_phi/shear_stress/shear_stress_nr_{a}_beta_{b}.csv (phi=0.69, 5 realizations, mean + s.e.);
PDI, phi_a/phi, phi_L/phi from gen_r4.pdi_phiL (exact radii); D2min from SUP/{fnr,rand}/species_dynamics/summary.csv
(selective: 3 realizations; random: 5 realizations; gdot=1e-6)."""
import json, numpy as np, pandas as pd, matplotlib as mpl
mpl.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "common"))
import sidata as D; from sidata import S
from oldstyle import FS, LS, AS, C_LA, C_SA, INK, MUTE, C_RAND, logminor
AL = [round(0.1 * i, 1) for i in range(1, 10)]
R = []
for a in AL:
    for b in D.BS:
        g, s, se = D.fixed_phi(a, b); lo, loe = D.low(g, s, se); pdi, phiL, phia, la = D.pdi_phiL(a, b)
        R.append(dict(a=a, b=b, low=lo, lowe=loe, pdi=pdi, phiL=phiL, phia=phia, la=la))
fig, axs = plt.subplots(2, 2, figsize=(12, 8.4)); fig.subplots_adjust(left=0.085, right=0.985, bottom=0.075, top=0.96, wspace=0.26, hspace=0.30)
for ax, key, xl, let in ((axs[0, 0], "pdi", r"$\mathrm{PDI}$", "a"), (axs[0, 1], "phia", r"$\phi_{\mathrm{a}}/\phi$", "b"), (axs[1, 0], "phiL", r"$\phi_{\mathrm{L}}/\phi$", "c")):
    for la, c in ((True, C_LA), (False, C_SA)):
        pts = [r for r in R if r["la"] == la and abs(r["b"] - 1) > 1e-9]
        ax.scatter([r[key] for r in pts if r["a"] != 0.5], [r["low"] for r in pts if r["a"] != 0.5], s=14, marker="o", facecolors=c if not la else "none", edgecolors=c, alpha=0.30, lw=0.7, zorder=1)
        p5 = sorted([r for r in pts if r["a"] == 0.5], key=lambda r: r[key])
        ax.errorbar([r[key] for r in p5], [r["low"] for r in p5], [r["lowe"] for r in p5], color=c, ls="--" if la else "-", lw=1.2, marker="o", ms=6.5,
                    mfc="none" if la else c, mec=c, mew=1.1, capsize=1.8, elinewidth=0.8, zorder=3)
    ax.axhline(D.FLOOR, color=MUTE, ls="--", lw=1.0)
    ax.set_yscale("log"); ax.set_ylim(3e-6, 4e-3); logminor(ax, "y")
    ax.set_xlabel(xl, labelpad=1); ax.set_ylabel(r"$\langle\sigma_{xy}\rangle(\dot\gamma=10^{-6})$", labelpad=1)
    S.letter(ax, let, dx=-0.15, dy=1.01)
H = [Line2D([], [], color=C_LA, ls="--", marker="o", mfc="none", mec=C_LA, ms=6.5, label=r"large active, $\alpha=0.5$"), Line2D([], [], color=C_SA, ls="-", marker="o", mfc=C_SA, mec=C_SA, ms=6.5, label=r"small active, $\alpha=0.5$"),
     Line2D([], [], ls="none", marker="o", mfc="none", mec=C_LA, alpha=0.4, ms=4, label=r"large active, other $\alpha$"), Line2D([], [], ls="none", marker="o", mfc=C_SA, mec=C_SA, alpha=0.4, ms=4, label=r"small active, other $\alpha$")]
axs[0, 0].legend(handles=H, loc="lower left", fontsize=LS - 3)
# d: D2min
ax = axs[1, 1]
ax.axvspan(0.47, 1.0, color=S.SHADE_LA, alpha=0.45, lw=0, zorder=0); ax.axvspan(1.0, 2.1, color=S.SHADE_SA, alpha=0.45, lw=0, zorder=0); ax.axvline(1, color="0.45", lw=0.9, ls=":")
CL, CS = "#c0392b", "#2471a3"
chk = {}
for f, tag, nrexp in (("fnr", "sel", 3), ("rand", "rnd", 5)):
    d = pd.read_csv(f"{D.SUP}/{f}/species_dynamics/summary.csv"); d = d[np.isclose(d.phi, 0.69)]
    for cls, c, mk in (("large", CL, "s"), ("small", CS, "o")):
        gq = d.groupby("beta")[f"d2min_{cls}"]; m, e, n = gq.mean(), gq.std(ddof=1) / np.sqrt(gq.count()), gq.count()
        chk[f"{tag}_{cls}"] = {str(k): round(float(v), 3) for k, v in m.items()}; chk[f"{tag}_n"] = sorted(set(map(int, n.values)))
        if tag == "sel":
            ax.errorbar(m.index, m.values, e.values, color=c, ls="-", lw=1.2, marker=mk, ms=6, mfc=c, mec=c, capsize=1.8, elinewidth=0.8, zorder=3)
        else:
            ax.errorbar(m.index, m.values, e.values, color=c, ls=":", lw=1.4, marker=mk, ms=5, mfc="white", mec=c, capsize=1.5, elinewidth=0.7, zorder=2)
ax.set_xscale("log"); ax.set_xlim(0.47, 2.1); ax.set_xticks([0.5, 0.7, 1, 1.4, 2]); ax.set_xticklabels([r"$0.5$", r"$0.7$", r"$1.0$", r"$1.4$", r"$2.0$"]); ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
ax.set_yscale("log"); logminor(ax, "y"); ax.set_ylim(1.9, 75); ax.set_yticks([2, 5, 10, 20, 50]); ax.set_yticklabels([r"$2$", r"$5$", r"$10$", r"$20$", r"$50$"]); ax.set_xlabel(r"$\beta=R_p/R_a$", labelpad=0); ax.set_ylabel(r"$D^2_{\min}$", labelpad=1)
H = [Line2D([], [], color=CL, ls="-", marker="s", mfc=CL, mec=CL, ms=6, label="selective, large"), Line2D([], [], color=CS, ls="-", marker="o", mfc=CS, mec=CS, ms=6, label="selective, small"),
     Line2D([], [], color=CL, ls=":", marker="s", mfc="white", mec=CL, ms=5, label="random, large"), Line2D([], [], color=CS, ls=":", marker="o", mfc="white", mec=CS, ms=5, label="random, small")]
ax.legend(handles=H, loc="upper center", fontsize=LS - 3, ncol=2, columnspacing=0.6)
S.letter(ax, "d", dx=-0.15, dy=1.01)
fig.savefig("figS4.png", dpi=600); fig.savefig("figS4.pdf")
p5 = {r["b"]: r for r in R if r["a"] == 0.5}
chk["phia_b05_b2"] = (p5[0.5]["phia"], p5[2.0]["phia"]); chk["pdi_b05_b2"] = (p5[0.5]["pdi"], p5[2.0]["pdi"])
pairs = list(zip(D.BS[:10], D.BS[10:][::-1]))
chk["d2_SA_gt_LA_pairs"] = {cls: sum(chk[f"sel_{cls}"][str(bh)] > chk[f"sel_{cls}"][str(bl)] for bl, bh in pairs) for cls in ("large", "small")}
json.dump(chk, open("figS4_checks.json", "w"), indent=1); print(json.dumps(chk, indent=0)[:3000])
