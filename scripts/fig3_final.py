"""Fig. 3 (final).  Real data only.  Run: python3 fig3_final.py   (writes fig3_final.{png,pdf}, fig3_final_preview.png, checks_fig3_final.json)
Sources (ROOT = data/, gen_r4 = scripts/common/gen_r4.py):
 a  ROOT/Fixed_Pe/shear_stress_pdfs/{active_passive,random_activation}/data/phi_{phi}_size_{beta}_sr_1.0e-06.csv   (PDFs pooled over realizations)
 b  ROOT/Fixed_Pe/shear_stress/{active_passive,random_activation}/data/shear_stress_phi_{phi}_beta_{beta}.csv     (mean +- s.e.m., five realizations); HB fit accepted if rel. error < 25 %
 c  Delta sigma = sigma_sel - sigma_rand at gdot = 1e-6, s.e. propagated in quadrature (same files as b, all 20 values of beta)
 d  low-shear stress (b files; passive/active from Fixed_Pe/shear_stress/{passive,active}) versus P_LL (selact_np/mech/m3_all.csv, per-realization, s.e. over five realizations)
 e  P_LL versus beta, same file
 f  P_LL of random activation resolved by active members / small neighbours: contact-count-weighted pool over the 20 values of beta, s.e. over the five realizations
"""
import sys, os, json, numpy as np, pandas as pd, matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from scipy.stats import spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "common"))
import gen_r4 as G
ROOT = G.ROOT
FP = os.path.join(ROOT, "Fixed_Pe", "shear_stress")
PD = os.path.join(ROOT, "Fixed_Pe", "shear_stress_pdfs")
A = pd.read_csv(os.path.join(ROOT, "mechanism", "m3_all.csv"))
CHK = {}

# ---------------- style: identical to fig1_final.py / fig2_final.py ----------------
FSs, LSs, ASs = 11.5, 9.5, 8.4
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False, "xtick.top": True, "ytick.right": True,
    "font.size": LSs, "axes.labelsize": FSs, "xtick.labelsize": LSs, "ytick.labelsize": LSs, "legend.fontsize": LSs,
    "legend.frameon": False, "legend.borderpad": 0.1, "legend.labelspacing": 0.15, "legend.handletextpad": 0.2,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5, "xtick.direction": "in", "ytick.direction": "in",
    "pdf.fonttype": 42, "savefig.dpi": 600,
})
C_LA, C_SA, C_RND, INK, MUTE, C_PAS = "darkred", "darkblue", "purple", "black", "0.40", "0.55"
SH_LA, SH_SA = "#f2d7d5", "#d6e0f0"
C_RNDL = "#c9a0c9"                      # light purple (phi = 0.68 bars)
FW, FH = 180.0, 114.0
fig = plt.figure(figsize=(FW / 25.4, FH / 25.4))
def ax_mm(x, y, w, h, **kw): return fig.add_axes([x / FW, y / FH, w / FW, h / FH], **kw)
def T(x, y, s, **kw): return fig.text(x / FW, y / FH, s, **kw)
def letter(x, y, s): T(x, y, r"$\mathbf{%s}$" % s, fontsize=FSs + 0.5, va="top", ha="left", color=INK)
def num(v, p): return "$" + ("%." + str(p) + "f") % v + "$"
def logminor(ax, which="both"):
    for a in ([ax.xaxis, ax.yaxis] if which == "both" else [getattr(ax, which + "axis")]):
        a.set_minor_locator(mpl.ticker.LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=20))
        a.set_minor_formatter(mpl.ticker.NullFormatter())
def pow10(ax, which, exps):
    getattr(ax, "set_%sticks" % which)([10.0 ** e for e in exps])
    getattr(ax, "set_%sticklabels" % which)([r"$10^{%d}$" % e for e in exps])
FLOOR = 5e-5
def floor_line(ax, x0, x1):
    ax.plot([x0, x1], [FLOOR, FLOOR], color="0.55", lw=0.5, ls=(0, (3, 2)), zorder=1)
def beta_axis(ax):
    ax.set_xscale("log"); ax.set_xlim(0.5 / 1.04, 2.0 * 1.04)
    ax.set_xticks([0.5, 0.7, 1.0, 1.4, 2.0]); ax.set_xticklabels([r"$0.5$", r"$0.7$", r"$1.0$", r"$1.4$", r"$2.0$"])
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xlabel(r"$\beta=R_p/R_a$", labelpad=1)
def shade(ax):
    ax.axvspan(0.5 / 1.1, 1.0, color=SH_LA, alpha=0.55, lw=0, zorder=0)
    ax.axvspan(1.0, 2.0 * 1.1, color=SH_SA, alpha=0.55, lw=0, zorder=0)
    ax.axvline(1.0, color="0.55", lw=0.5, ls=(0, (1, 1.5)), zorder=1)

# marker language (Fig. 2): open red circle = large active, filled blue circle = small active (System I, alpha=0.5);
# grey square = all passive, black open diamond = all active; purple hexagon = random activation
MK = dict(la=("o", "none", C_LA), sa=("o", C_SA, C_SA), rnd=("h", C_RND, C_RND), pas=("s", C_PAS, C_PAS), act=("D", "none", INK))

# ---------------- geometry (mm; identical grid to Fig. 2) ----------------
R1, R2, H = 64.0, 12.0, 41.0
XA, XB, XC, WA = 14.0, 71.0, 128.0, 40.0
axa = ax_mm(XA, R1, WA, H); axb = ax_mm(XB, R1, WA, H); axc = ax_mm(XC, R1, WA, H)
axd = ax_mm(XA, R2, WA, H); axe = ax_mm(XB, R2, WA, H); axf = ax_mm(XC, R2, WA, H)
TOPL, BOTL = R1 + H + 7.5, R2 + H + 7.5
for x, y, s in [(1.5, TOPL, "a"), (58.0, TOPL, "b"), (115.0, TOPL, "c"), (1.5, BOTL, "d"), (58.0, BOTL, "e"), (115.0, BOTL, "f")]:
    letter(x, y, s)

def flow(sub, phi, b):
    d = np.genfromtxt(os.path.join(FP, sub, "data", "shear_stress_phi_%.2f_beta_%.2f.csv" % (phi, b)), delimiter=",", names=True)
    n = d.dtype.names
    g = d[n[0]]; s = d[n[1]]; se = d[n[2]] if len(n) > 2 else None
    return g, s, se
PH = [(0.69, True), (0.68, False)]       # (phi, main)
CURVES = [("active_passive", 0.5, "la", "large active"), ("active_passive", 2.0, "sa", "small active"), ("random_activation", 0.5, "rnd", "random")]

# ---------------- a: PDFs ----------------
for phi, main in PH:
    for sub, b, key, _ in CURVES:
        x, y = G.load_pdf(os.path.join(PD, sub, "data", "phi_%.2f_size_%.2f_sr_1.0e-06.csv" % (phi, b)))
        mk, mfc, c = MK[key]
        axa.plot(x, y, color=c, lw=1.1 if main else 0.6, alpha=1 if main else 0.6, zorder=3 if main else 2, ls="-" if main else (0, (3, 1.5)))
        xm = np.geomspace(1.6e-5, 2.4e-3, 9 if main else 7) * (1.0 if main else 1.08)
        ym = np.interp(np.log(xm), np.log(x), y, left=np.nan, right=np.nan)
        ok = np.isfinite(ym) & (ym > 90)
        axa.plot(xm[ok], ym[ok], mk, ms=(4.4 if mk != "h" else 5.0) if main else 3.4, mfc=mfc, mec=c, mew=0.7, alpha=1 if main else 0.7, zorder=4 if main else 2, ls="")
axa.set_xscale("log"); axa.set_yscale("log"); axa.set_xlim(1e-5, 3e-3); axa.set_ylim(80, 1e5); logminor(axa)
pow10(axa, "x", [-5, -4, -3]); pow10(axa, "y", [2, 3, 4, 5])
axa.set_xlabel(r"$|\sigma_{xy}|$", labelpad=1); axa.set_ylabel(r"$\mathrm{PDF}$", labelpad=1)
axa.text(1.2e-5, 8.5e4, "small active", color=C_SA, fontsize=ASs, va="top")
axa.text(1.2e-5, 3.6e4, "random", color=C_RND, fontsize=ASs, va="top")
axa.text(2.7e-3, 8.5e4, "large active", color=C_LA, fontsize=ASs, va="top", ha="right")
axa.text(2.7e-3, 3.6e4, r"$\dot\gamma=10^{-6}$", color=MUTE, fontsize=ASs, va="top", ha="right")
# phi key (line style)
for i, (lab, ls, lw, al) in enumerate([(r"$\phi=0.69$", "-", 1.1, 1), (r"$\phi=0.68$", (0, (3, 1.5)), 0.6, 0.7)]):
    yy = 0.655 - 0.095 * i
    axa.plot([0.50, 0.62], [yy, yy], transform=axa.transAxes, color="0.35", lw=lw, ls=ls, alpha=al)
    axa.text(0.65, yy, lab, transform=axa.transAxes, fontsize=ASs, va="center", ha="left", color="0.25")

# ---------------- b: flow curves ----------------
gg = np.geomspace(5e-7, 1.5e-2, 100)
low = {}
for phi, main in PH:
    for sub, b, key, _ in CURVES:
        g, s, se = flow(sub, phi, b); mk, mfc, c = MK[key]
        sy, k, n, rel, ok = G.fit_hb(g, s); acc = bool(ok and np.isfinite(rel) and rel < 0.25)
        CHK["HB_%s_%.2f_%s" % (key, phi, "x")] = dict(sigmaY=float(sy), rel=float(rel), accepted=acc)
        if acc:
            axb.plot(gg, G.hb(gg, sy, k, n), color=c, lw=0.9 if main else 0.6, alpha=0.9 if main else 0.6, zorder=2, ls="-" if main else (0, (3, 1.5)))
        else:
            axb.plot(g, s, color=c, lw=0.6, alpha=0.8 if main else 0.5, zorder=2, ls=(0, (1, 1.6)))
        axb.errorbar(g, s, yerr=se, fmt=mk, ms=(4.4 if mk != "h" else 5.0) if main else 3.4, mfc=mfc, mec=c, mew=0.7, ecolor=c, elinewidth=0.6,
                     capsize=1.5, capthick=0.6, alpha=1 if main else 0.6, zorder=4 if main else 3)
        low[(key, phi)] = (float(s[0]), float(se[0]))
        CHK["low_%s_%.2f" % (key, phi)] = [float(s[0]), float(se[0])]
axb.set_xscale("log"); axb.set_yscale("log"); axb.set_xlim(5e-7, 2e-2); axb.set_ylim(2e-6, 5e-2); logminor(axb)
pow10(axb, "x", [-6, -4, -2]); pow10(axb, "y", [-5, -4, -3, -2])
axb.set_xlabel(r"$\dot\gamma$", labelpad=1); axb.set_ylabel(r"$\langle\sigma_{xy}\rangle$", labelpad=1)
floor_line(axb, 5e-7, 2e-2)
axb.text(1.7e-2, FLOOR * 1.12, "floor", fontsize=ASs - 0.9, color="0.45", ha="right", va="bottom")
sL, sR = low[("la", 0.69)][0], low[("rnd", 0.69)][0]
rat = sL / sR; CHK["ratio_sel_over_rnd_0.69"] = rat
axb.annotate("", xy=(1e-6, sR * 1.3), xytext=(1e-6, sL * 0.72), arrowprops=dict(arrowstyle="<->", lw=0.6, color=MUTE, shrinkA=0, shrinkB=0, mutation_scale=5))
axb.text(1.5e-6, 1.5e-4, r"$\times%.1f$" % rat, fontsize=ASs, color=MUTE, va="center")
axb.text(6.5e-7, 1.15e-3, "large active", color=C_LA, fontsize=ASs, va="bottom")
axb.text(1.6e-4, 2.4e-5, "random", color=C_RND, fontsize=ASs, va="center")
axb.text(3.0e-4, 7.0e-6, "small active", color=C_SA, fontsize=ASs, va="center")
for i, (lab, ls, lw, al) in enumerate([(r"$\phi=0.69$", "-", 0.9, 1), (r"$\phi=0.68$", (0, (3, 1.5)), 0.6, 0.7)]):
    yy = 0.915 - 0.095 * i
    axb.plot([0.50, 0.62], [yy, yy], transform=axb.transAxes, color="0.35", lw=lw, ls=ls, alpha=al)
    axb.text(0.65, yy, lab, transform=axb.transAxes, fontsize=ASs, va="center", ha="left", color="0.25")

# ---------------- c: Delta sigma ----------------
betas = sorted({float(f.split("_beta_")[1][:-4]) for f in os.listdir(os.path.join(FP, "random_activation", "data")) if "phi_0.69" in f})
shade(axc); axc.axhline(0, color="0.35", lw=0.5, zorder=1)
DS = {}
for phi, main in PH:
    xs, ys, es = [], [], []
    for b in betas:
        gs, ss, ees = flow("active_passive", phi, b); gr, sr, er = flow("random_activation", phi, b)
        xs.append(b); ys.append((ss[0] - sr[0]) * 1e4); es.append(np.hypot(ees[0], er[0]) * 1e4)
    xs, ys, es = map(np.array, (xs, ys, es)); DS[phi] = (xs, ys, es)
    col, mk, mfc = (INK, "o", INK) if main else ("0.45", "s", "white")
    axc.plot(xs, ys, color=col, lw=0.9 if main else 0.7, ls="-" if main else (0, (3, 1.5)), zorder=3 if main else 2, alpha=1 if main else 0.9)
    axc.errorbar(xs, ys, yerr=es, fmt=mk, ms=3.6 if main else 3.2, mfc=mfc, mec=col, mew=0.7, ecolor=col, elinewidth=0.6, capsize=1.3, capthick=0.6, zorder=4 if main else 3, ls="")
    z = ys / es
    CHK["dsigma_%.2f" % phi] = dict(beta=xs.tolist(), d_1e4=ys.tolist(), se_1e4=es.tolist(),
                                    beta_gt2se_pos=[float(v) for v, zz in zip(xs, z) if zz > 2], beta_lt_m2se=[float(v) for v, zz in zip(xs, z) if zz < -2],
                                    all_positive_below1=bool(np.all(ys[xs < 1] > 0)))
beta_axis(axc); axc.set_ylim(-3.2, 5.3); axc.set_yticks([-2, 0, 2, 4]); axc.set_yticklabels([r"$-2$", r"$0$", r"$2$", r"$4$"])
axc.set_ylabel(r"$\Delta\sigma\ (10^{-4})$", labelpad=1)
axc.text(0.5 / 1.04 * 1.02, 5.15, "large active", color=C_LA, fontsize=ASs, va="top")
axc.text(2.0 * 1.04 / 1.02, 5.15, "small active", color=C_SA, fontsize=ASs, va="top", ha="right")
for i, (lab, col, mk, mfc) in enumerate([(r"$\phi=0.69$", INK, "o", INK), (r"$\phi=0.68$", "0.45", "s", "white")]):
    yy = 0.70 - 0.105 * i
    axc.plot([0.60], [yy], mk, ms=3.4, mfc=mfc, mec=col, mew=0.7, transform=axc.transAxes, ls="")
    axc.text(0.66, yy, lab, transform=axc.transAxes, fontsize=ASs, va="center", ha="left", color="0.2")

# ---------------- d: low-shear stress vs P_LL ----------------
def pll_state(sset, phi, beta, alpha=None):
    D = A[(A.set == sset) & (A.phi == phi) & np.isclose(A.beta, beta)]
    if alpha is not None: D = D[np.isclose(D.alpha, alpha)]
    v = D.sort_values("idx").P_LL.values
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))), len(v)
def sig_low(sub, phi, b):
    g, s, se = flow(sub, phi, b); return float(s[0]), (float(se[0]) if se is not None else None)
# faint background: the other values of beta at alpha=0.5 (selective, random)
bg = {"sel": [], "rnd": []}
for b in betas:
    for tag, sset, sub, alpha in [("sel", "sel", "active_passive", 0.5), ("rnd", "rnd", "random_activation", None)]:
        p, pe, n = pll_state(sset, 0.69, b, alpha); s0, _ = sig_low(sub, 0.69, b); bg[tag].append((b, p, s0))
for tag in bg:
    a_ = np.array(bg[tag]); CHK["spearman_%s_over_beta" % tag] = float(spearmanr(a_[:, 1], a_[:, 2])[0])
    for b, p, s0 in bg[tag]:
        if np.isclose(b, 0.5) or (tag == "sel" and np.isclose(b, 2.0)): continue
        c = C_RND if tag == "rnd" else (C_LA if b < 1 else C_SA)
        axd.plot(p, s0, "o" if tag == "sel" else "h", ms=2.2, mfc=c, mec="none", alpha=0.28, zorder=1, ls="")
pts = [("pas", pll_state("pas", 0.69, 0.5), sig_low("passive", 0.69, 0.5)), ("la", pll_state("sel", 0.69, 0.5, 0.5), sig_low("active_passive", 0.69, 0.5)),
       ("rnd", pll_state("rnd", 0.69, 0.5), sig_low("random_activation", 0.69, 0.5)), ("sa", pll_state("sel", 0.69, 2.0, 0.5), sig_low("active_passive", 0.69, 2.0)),
       ("act", pll_state("act", 0.69, 0.5), sig_low("active", 0.69, 0.5))]
for key, (p, pe, n), (s0, se) in pts:
    mk, mfc, c = MK[key]
    axd.errorbar([p], [s0], xerr=[pe], yerr=None if se is None else [se], fmt=mk, ms={"h": 5.2, "D": 4.2}.get(mk, 4.8), mfc=mfc, mec=c, mew=0.8, ecolor=c, elinewidth=0.6, capsize=1.0, capthick=0.6, zorder=4)
    CHK["d_%s" % key] = dict(P_LL=p, P_LL_se=pe, n_real=n, sigma_low=s0, sigma_se=se)
axd.set_yscale("log"); axd.set_xlim(0.08, 0.72); axd.set_ylim(2e-6, 3e-3); logminor(axd, "y")
pow10(axd, "y", [-5, -4, -3]); axd.set_xticks([0.2, 0.4, 0.6]); axd.set_xticklabels([r"$0.2$", r"$0.4$", r"$0.6$"])
axd.set_xlabel(r"$P_{\mathrm{LL}}\ (\Delta\gamma=0.5)$", labelpad=1); axd.set_ylabel(r"$\langle\sigma_{xy}\rangle\,(\dot\gamma=10^{-6})$", labelpad=1)
axd.plot([0.08, 0.72], [FLOOR, FLOOR], color="0.55", lw=0.5, ls=(0, (3, 2)), zorder=1)
axd.text(0.71, FLOOR * 1.12, "floor", fontsize=ASs - 0.9, color="0.45", ha="right", va="bottom")
P = {k: v for k, v, _ in [(k, p, s) for k, (p, pe, n), s in pts]}
Sg = {k: s[0] for k, _, s in pts}
axd.text(P["pas"] - 0.02, Sg["pas"] * 1.35, "all passive", color="0.35", fontsize=ASs, ha="right", va="bottom")
axd.text(P["la"] - 0.025, Sg["la"] * 0.80, "large\nactive", color=C_LA, fontsize=ASs, ha="right", va="top", linespacing=0.95)
axd.text(P["rnd"] + 0.025, Sg["rnd"] * 1.0, "random", color=C_RND, fontsize=ASs, ha="left", va="center")
axd.text(P["sa"] + 0.025, Sg["sa"] * 0.95, "small active", color=C_SA, fontsize=ASs, ha="left", va="center")
axd.text(P["act"] + 0.025, Sg["act"] * 1.0, "all active", color=INK, fontsize=ASs, ha="left", va="center")

# ---------------- e: P_LL vs beta ----------------
shade(axe)
def curve(sset, alpha=None, phi=0.69):
    D = A[(A.set == sset) & (A.phi == phi)]
    if alpha is not None: D = D[np.isclose(D.alpha, alpha)]
    g = D.groupby("beta").P_LL; return g.mean().index.values, g.mean().values, g.sem().values
E = {}
for key, args, lw, zo in [("pas", ("pas",), 0.8, 2), ("act", ("act",), 0.8, 2), ("rnd", ("rnd",), 0.8, 3), ("sel", ("sel", 0.5), 0.9, 4)]:
    x, y, e = curve(*args); E[key] = (x, y, e)
    CHK["e_%s" % key] = dict(max_se=float(np.nanmax(e)), PLL_at_05=float(y[np.isclose(x, 0.5)][0]), PLL_at_2=float(y[np.isclose(x, 2.0)][0]))
    if key == "sel":
        for m_, (mk, mfc, c) in [(x < 1, MK["la"]), (x > 1, MK["sa"])]:
            axe.plot(x[m_], y[m_], color=c, lw=lw, zorder=zo)
            axe.errorbar(x[m_], y[m_], yerr=e[m_], fmt=mk, ms=3.6, mfc=mfc, mec=c, mew=0.7, ecolor=c, elinewidth=0.5, capsize=0, zorder=zo + 1, ls="")
    else:
        mk, mfc, c = MK[key]
        axe.plot(x, y, color=c, lw=lw, zorder=zo, alpha=0.9)
        axe.errorbar(x, y, yerr=e, fmt=mk, ms={"h": 4.2, "D": 3.2}.get(mk, 3.4), mfc=mfc, mec=c, mew=0.7, ecolor=c, elinewidth=0.5, capsize=0, zorder=zo + 1, ls="")
beta_axis(axe); axe.set_ylim(0, 0.8); axe.set_yticks([0, 0.2, 0.4, 0.6, 0.8]); axe.set_yticklabels([r"$0$", r"$0.2$", r"$0.4$", r"$0.6$", r"$0.8$"])
axe.set_ylabel(r"$P_{\mathrm{LL}}$", labelpad=1)
# legend in the empty lower centre
LG = [("pas", "all passive"), ("rnd", "random"), ("sel", "selective"), ("act", "all active")]
def hnd(key):
    if key == "sel":
        a_ = Line2D([], [], marker="o", ms=3.8, mfc="none", mec=C_LA, mew=0.7, ls=""); b_ = Line2D([], [], marker="o", ms=3.8, mfc=C_SA, mec=C_SA, mew=0.7, ls="")
        return (a_, b_)
    mk, mfc, c = MK[key]; return Line2D([], [], marker=mk, ms={"h": 4.6, "D": 3.4}.get(mk, 3.8), mfc=mfc, mec=c, mew=0.7, ls="")
axe.legend([hnd(k) for k, _ in LG], [l for _, l in LG], handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0)}, loc="lower center", ncol=1, fontsize=ASs - 0.2,
           handlelength=1.5, handletextpad=0.2, labelspacing=0.2, columnspacing=0.6, borderaxespad=0.3, bbox_to_anchor=(0.5, 0.0))

# ---------------- f: P_LL in random mixtures, by local activity ----------------
GROUPS = [("act0", r"$0$"), ("act1", r"$1$"), ("act2", r"$2$"), ("smP", "none"), ("smA", r"$\geq1$")]
xpos = np.array([0, 1, 2, 3.45, 4.45]); wb = 0.38
def pooled(phi, k):
    R = A[(A.set == "rnd") & (A.phi == phi)]
    est = []
    for i, g in R.groupby("idx"):
        n = g["n_LL_" + k]; est.append(np.nansum(g["P_LL_" + k] * n) / n.sum())
    Rn = R["n_LL_" + k]; allv = np.nansum(R["P_LL_" + k] * Rn) / Rn.sum()
    return float(allv), float(np.std(est, ddof=1) / np.sqrt(len(est)))
for j, (phi, col) in enumerate([(0.69, C_RND), (0.68, C_RNDL)]):
    vals = [pooled(phi, k) for k, _ in GROUPS]
    CHK["f_%.2f" % phi] = {k: v for (k, _), v in zip(GROUPS, vals)}
    axf.bar(xpos + (j - 0.5) * wb, [v[0] for v in vals], width=wb, color=col, lw=0, zorder=2)
    axf.errorbar(xpos + (j - 0.5) * wb, [v[0] for v in vals], yerr=[v[1] for v in vals], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.0, capthick=0.6, zorder=3)
axf.set_xticks(xpos); axf.set_xticklabels([l for _, l in GROUPS], fontsize=ASs, linespacing=1.0)
axf.tick_params(axis="x", which="both", bottom=False, top=False, pad=2.0)
axf.set_xlim(-0.75, 5.1); axf.set_ylim(0, 0.8); axf.set_yticks([0, 0.2, 0.4, 0.6, 0.8]); axf.set_yticklabels([r"$0$", r"$0.2$", r"$0.4$", r"$0.6$", r"$0.8$"])
axf.set_ylabel(r"$P_{\mathrm{LL}}$ (random)", labelpad=1)
T(XC + 12.0, R2 - 5.2, "active members", fontsize=ASs, ha="center", va="top", color="0.25")
T(XC + 32.0, R2 - 5.2, "small active\nneighbours", fontsize=ASs, ha="center", va="top", color="0.25", linespacing=1.0)
pa = (mpl.patches.Patch(color=C_RND), mpl.patches.Patch(color=C_RNDL))
axf.legend([mpl.patches.Patch(color=C_RND), mpl.patches.Patch(color=C_RNDL)], [r"$\phi=0.69$", r"$\phi=0.68$"], loc="upper right", ncol=2, handlelength=1.1, handletextpad=0.4, columnspacing=0.8,
           fontsize=ASs, bbox_to_anchor=(1.0, 0.985), borderaxespad=0.1)

fig.savefig("fig3_final.pdf"); fig.savefig("fig3_final.png", dpi=600); fig.savefig("fig3_final_preview.png", dpi=200)
json.dump(CHK, open("checks_fig3_final.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in CHK.items() if not k.startswith(("HB_",))}, indent=0, default=float)[:6000])
