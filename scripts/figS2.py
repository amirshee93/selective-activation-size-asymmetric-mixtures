"""Supplementary Fig. S2: selective activation between the two homogeneous limits, across all size ratios (alpha=0.5).
Data: ROOT/Fixed_Pe/shear_stress/{passive,active}/data/shear_stress_phi_{phi}_beta_{b}.csv (realization-mean flow curves,
no s.e. stored), .../active_passive/data (selective, mean + s.e. over 5 realizations), .../random_activation/data (mean + s.e.)."""
import json, numpy as np, matplotlib as mpl
mpl.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "common"))
import sidata as D; from sidata import G, S
from oldstyle import FS, LS, AS, C_LA, C_SA, INK, MUTE, C_PAS, C_RAND, logminor
BL = D.BS[:10]; BH = D.BS[10:][::-1]   # conjugate pairs BL[i] <-> BH[i]
def L(sub, phi, b):
    g, s, se = D.protocol(sub, phi, b); return D.low(g, s, se)
fig = plt.figure(figsize=(12, 8.4))
Y1, Y2, HH = 0.575, 0.075, 0.385
axa = fig.add_axes([0.085, Y1, 0.38, HH]); axp = fig.add_axes([0.60, Y1, 0.38, HH]); axb = fig.add_axes([0.085, Y2, 0.38, HH]); axc = fig.add_axes([0.60, Y2, 0.38, HH])
CH = {}
# a: phi = 0.69
phi = 0.69
for b0, b1 in ((0.47, 1.0), (1.0, 2.1)):
    axa.axvspan(b0, b1, color=S.SHADE_LA if b1 == 1.0 else S.SHADE_SA, alpha=0.45, lw=0, zorder=0)
axa.axvline(1, color="0.45", lw=0.9, ls=":", zorder=1)
pas = np.array([L("passive", phi, b)[0] for b in D.BS]); act = np.array([L("active", phi, b)[0] for b in D.BS])
sel = np.array([L("active_passive", phi, b) for b in D.BS]); rnd = np.array([L("random_activation", phi, b) for b in D.BS])
axa.plot(D.BS, pas, "-", color=C_PAS, lw=1.0, marker="s", mfc="none", mec=C_PAS, ms=5.5, label="passive")
axa.plot(D.BS, act, "-", color=INK, lw=1.0, marker="D", mfc="none", mec=INK, ms=5, label="fully active")
axa.errorbar(D.BS, rnd[:, 0], rnd[:, 1], color=C_RAND, lw=1.0, marker="^", mfc="none", mec=C_RAND, ms=5.5, capsize=1.5, elinewidth=0.8, label="random")
axa.errorbar(BL, sel[:10, 0], sel[:10, 1], color=C_LA, lw=1.2, ls="--", marker="o", mfc="none", mec=C_LA, ms=6, capsize=1.5, elinewidth=0.8, label="large active")
axa.errorbar(D.BS[10:], sel[10:, 0], sel[10:, 1], color=C_SA, lw=1.2, marker="o", mfc=C_SA, mec=C_SA, ms=6, capsize=1.5, elinewidth=0.8, label="small active")
axa.axhline(D.FLOOR, color=MUTE, ls="--", lw=1.0)
axa.set_xscale("log"); axa.set_xlim(0.47, 2.1); axa.set_xticks([0.5, 0.7, 1, 1.4, 2]); axa.set_xticklabels([r"$0.5$", r"$0.7$", r"$1.0$", r"$1.4$", r"$2.0$"]); axa.xaxis.set_minor_locator(mpl.ticker.NullLocator())
axa.set_yscale("log"); axa.set_ylim(2e-6, 5e-2); logminor(axa, "y")
axa.set_xlabel(r"$\beta=R_p/R_a$", labelpad=0); axa.set_ylabel(r"$\langle\sigma_{xy}\rangle(\dot\gamma=10^{-6})$", labelpad=0)
axa.legend(loc="upper center", ncol=2, fontsize=LS - 3, columnspacing=0.5, handlelength=1.5)
S.letter(axa, "a", dx=-0.15, dy=1.01)

# b: PDFs of |sigma_xy| at beta=2.00 (and beta=0.50) for the three ways of driving the radii
PM = {}
for sub, c, ls, mk, lab in (("passive", C_PAS, "--", "s", "passive"), ("active", INK, "-.", "D", "fully active"), ("active_passive", C_SA, "-", "o", "small active (selective)")):
    x, y = G.load_pdf(f"{D.ROOT}/Fixed_Pe/shear_stress_pdfs/{sub}/data/phi_0.69_size_2.00_sr_1.0e-06.csv")
    axp.plot(x, y, color=c, ls=ls, lw=1.4, marker=mk, markevery=0.08, ms=5.5, mfc="none" if sub != "active_passive" else c, mec=c, label=lab)
    d = np.genfromtxt(f"{D.ROOT}/Fixed_Pe/shear_stress_pdfs/{sub}/data/phi_0.69_size_2.00_sr_1.0e-06.csv", delimiter=",", names=True)
    ss = np.linspace(0, np.abs(d["sigma_xy"]).max(), 4000); pp = np.interp(ss, d["sigma_xy"], d["pdf"], left=0, right=0) + np.interp(-ss, d["sigma_xy"], d["pdf"], left=0, right=0)
    PM[sub] = float(np.trapezoid(ss * pp, ss) / np.trapezoid(pp, ss)); PM[sub + "_peak"] = float(x[np.argmax(y)])
axp.set_xscale("log"); axp.set_yscale("log"); axp.set_xlim(1e-5, 2.5e-3); axp.set_ylim(8e1, 3e4); logminor(axp)
axp.set_xlabel(r"$|\sigma_{xy}|$", labelpad=0); axp.set_ylabel(r"$\mathrm{PDF}(\dot\gamma=10^{-6})$", labelpad=0)
axp.text(0.96, 0.95, r"$\phi=0.69,\ \beta=2.00$", transform=axp.transAxes, ha="right", va="top", fontsize=AS)
axp.legend(loc="lower left", fontsize=LS - 3)
S.letter(axp, "b", dx=-0.15, dy=1.01)
# c: beta vs 1/beta symmetry of the homogeneous limits
PH = {0.68: ("o", "#2a9d8f"), 0.69: ("s", "#e76f51"), 0.70: ("D", "#264653")}
sym = {}
for sub, mfc in (("passive", "none"), ("active", None)):
    for phi, (mk, c) in PH.items():
        x = np.array([L(sub, phi, b)[0] for b in BL]); y = np.array([L(sub, phi, b)[0] for b in BH])
        axb.plot(x, y, ls="none", marker=mk, ms=6, mec=c, mfc=(c if mfc is None else "none"), mew=1.1)
        sym[f"{sub}_{phi}"] = dict(maxrel=float(np.max(np.abs(y / x - 1))), rel=[round(float(v), 3) for v in y / x - 1], x=[float(v) for v in x])
xx = np.array([1e-6, 1e-2]); axb.plot(xx, xx, color=MUTE, lw=0.9, ls=":", zorder=0)
axb.axvline(D.FLOOR, color=MUTE, ls="--", lw=1.0); axb.axhline(D.FLOOR, color=MUTE, ls="--", lw=1.0)
axb.set_xscale("log"); axb.set_yscale("log"); axb.set_xlim(1e-6, 4e-3); axb.set_ylim(1e-6, 4e-3); logminor(axb)
axb.set_xlabel(r"$\langle\sigma_{xy}\rangle(\beta)$, $\beta<1$", labelpad=0); axb.set_ylabel(r"$\langle\sigma_{xy}\rangle(1/\beta)$", labelpad=0)
H = [Line2D([], [], ls="none", marker=PH[p][0], mec=PH[p][1], mfc="none", ms=6, label=rf"$\phi={p:.2f}$") for p in PH]
H += [Line2D([], [], ls="none", marker="o", mec=INK, mfc="none", ms=6, label="passive"), Line2D([], [], ls="none", marker="o", mec=INK, mfc=INK, ms=6, label="fully active")]
axb.legend(handles=H, loc="upper left", fontsize=LS - 3)
S.letter(axb, "c", dx=-0.15, dy=1.01)
# c: relative position w between the limits, all conjugate pairs
W = {}
for phi, (mk, c) in PH.items():
    for bs, lo in ((BL, True), (BH, False)):
        xs, ws, es = [], [], []
        for b in bs:
            sp = L("passive", phi, b)[0]; sa = L("active", phi, b)[0]; s, se = L("active_passive", phi, b)
            xs.append(max(b, 1 / b)); ws.append((s - sa) / (sp - sa)); es.append(se / (sp - sa))
        o = np.argsort(xs); xs, ws, es = np.array(xs)[o], np.array(ws)[o], np.array(es)[o]
        axc.errorbar(xs, ws, es, color=c, ls="--" if lo else "-", lw=1.1, marker=mk, ms=5.5, mec=c, mfc="none" if lo else c, capsize=1.5, elinewidth=0.8)
        W[f"{phi}_{'LA' if lo else 'SA'}"] = dict(zip([round(float(v), 2) for v in xs], [round(float(v), 3) for v in ws]))
axc.axhline(0, color=MUTE, lw=0.8, ls=":"); axc.axhline(1, color=MUTE, lw=0.8, ls=":")
axc.set_xscale("log"); axc.set_xlim(1.0, 2.1); axc.set_xticks([1.0, 1.2, 1.5, 2.0]); axc.set_xticklabels([r"$1.0$", r"$1.2$", r"$1.5$", r"$2.0$"]); axc.xaxis.set_minor_locator(mpl.ticker.NullLocator())
axc.set_ylim(-0.12, 1.32); axc.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); axc.set_xlabel(r"$\max(\beta,1/\beta)$", labelpad=0); axc.set_ylabel(r"$w$", labelpad=0)
H = [Line2D([], [], color=INK, ls="--", marker="o", mfc="none", mec=INK, ms=6, label=r"large active, $\beta<1$"), Line2D([], [], color=INK, ls="-", marker="o", mfc=INK, mec=INK, ms=6, label=r"small active, $\beta>1$")]
axc.legend(handles=H, loc="upper left", fontsize=LS - 3)
S.letter(axc, "d", dx=-0.15, dy=1.01)
fig.savefig("figS2.png", dpi=600); fig.savefig("figS2.pdf")
# checks at phi=0.69
i05, i096, i2 = D.BS.index(0.5), D.BS.index(0.96), D.BS.index(2.0)
act_res = {}
for b in D.BS:
    g, s, se = D.protocol("active", 0.69, b); act_res[b] = D.classify(g, s)[0]
fa_res_pairs = [(bl, bh) for bl, bh in zip(BL, BH) if act_res[bl] and act_res[bh]]
fa_rel = [abs(L("active", 0.69, bh)[0] / L("active", 0.69, bl)[0] - 1) for bl, bh in fa_res_pairs]
chk = dict(pdf_mean_abs=PM, w069=W["0.69_LA"] | W["0.69_SA"], sel_over_act_b05=float(sel[i05, 0] / act[i05]), sel_low_b2=float(sel[i2, 0]), pas_over_sel_b2=float(pas[i2] / sel[i2, 0]),
           sym=sym, fully_active_resolved_betas=[b for b in D.BS if act_res[b]], fa_resolved_pair_maxrel=float(max(fa_rel)) if fa_rel else None,
           passive_resolved_all=all(D.classify(*D.protocol("passive", 0.69, b)[:2])[0] for b in D.BS), W=W,
           rnd_below_sel_LA=[bool(rnd[i, 0] < sel[i, 0]) for i in range(10)], act_below_floor=[b for b, v in zip(D.BS, act) if v < D.FLOOR])
json.dump(chk, open("figS2_checks.json", "w"), indent=1); print(json.dumps({k: chk[k] for k in ["w069", "sel_over_act_b05", "sel_low_b2", "pas_over_sel_b2", "fully_active_resolved_betas", "fa_resolved_pair_maxrel", "passive_resolved_all", "act_below_floor"]}, indent=0))
print({k: v["maxrel"] for k, v in sym.items()}); print(PM)
