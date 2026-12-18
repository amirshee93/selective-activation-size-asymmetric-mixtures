"""Extended Data Fig. 3 (final).  Real data only.  Run: python3 edfig3_final.py
(writes edfig3_final.{png,pdf}, edfig3_final_preview.png, checks_edfig3_final.json)
Sources (ROOT = data/):
  a-c  ROOT/Fixed_Pe/shear_stress/{passive,active,active_passive}/data/shear_stress_phi_*_beta_*.csv : alpha = 0.5 phi-scan,
       realization-mean flow curves (N = 1000, Pe = 10; passive and fully active files carry no s.e.).
  d    ROOT/Fixed_phi/shear_stress/shear_stress_nr_{alpha}_beta_{beta}.csv : phi = 0.69 grid (Fig. 2c / ED Figs. 1-2);
       sigma_Y classification by gen_r4.collect_fixed_phi (main-text rule, identical to Fig. 2c and ED Fig. 1).
       System I Stokes: data/stokes/alpha0.50_phi0.69_{fixed_v0,species_pe}.csv.
  Companion master curve (Polydispersity v61, Eq. 1 / Table 1: merged onset at Pe=10, held fixed) and HB fit + companion acceptance rule:
       analysis/companion_collapse/analysis.py.  Bootstrap s.d. of sigma_Y and of the member shifts s (300 resamples) and the
       branch fits are read from data/companion_collapse_v61/{states_all.csv, member_shifts.csv, branch_results.json};
       every point estimate (sigma_Y, x, Lambda, s, branch lines, low-shear stresses) is recomputed here from the raw curves
       and compared in checks_edfig3_final.json.
No values are interpolated; lines join adjacent measured phi only.
"""
import sys, os, re, glob, json, numpy as np, pandas as pd, matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from scipy.optimize import minimize_scalar, minimize
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "common"))
import gen_r4 as G
FC = os.path.join(G.ROOT, "companion_collapse_v61") + "/"
_ANA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis", "companion_collapse", "analysis.py")
exec(open(_ANA).read().split("# ---------------- load states")[0])   # master, hill, Lam, ath, hbfit, accept_comp, TS3
ROOT = G.ROOT

# ---------------- style: identical to fig1-4_final.py / edfig1-2_final.py ----------------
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
C_LA, C_SA, INK, MUTE, C_PAS = "darkred", "darkblue", "black", "0.40", "0.55"
FLOOR, YMIN, YMAX = 5e-5, 1e-5, 3e-3
EB = dict(elinewidth=0.6, capsize=1.2, capthick=0.6)
FW, FH = 180.0, 128.0
CHK = {"provenance": __doc__}
TUP = dict(handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)})
def shade(cmap, t): return mpl.colormaps[cmap](0.38 + 0.62 * t)

# ---------------- a-c data: refit every alpha = 0.5 scan state from the raw curves ----------------
FP = os.path.join(ROOT, "Fixed_Pe", "shear_stress")
raw = []
for alloc, sub in [("selective", "active_passive"), ("passive", "passive"), ("fully_active", "active"), ("random", "random_activation")]:
    for p in sorted(glob.glob(f"{FP}/{sub}/data/shear_stress_phi_*.csv")):
        m = re.search(r"phi_([0-9.]+)_beta_([0-9.]+)\.csv", p); phi, b = float(m[1]), float(m[2]); d = pd.read_csv(p)
        g = d.iloc[:, 0].values.astype(float); s = d.iloc[:, 1].values.astype(float); k = np.argsort(g); g, s = g[k], s[k]
        lab = alloc if alloc != "selective" else ("large_active" if b < 0.99 else ("small_active" if b > 1.01 else "beta~1"))
        sy, e, rr = hbfit(g, s); L = Lam(0.5, b)
        raw.append(dict(label=lab, phi=phi, beta=b, Lambda=L, x=phi - ath(L), sy=sy, sye=e, rr=rr, yc=accept_comp(sy, e, rr), low=s[0], g0=g[0]))
R = pd.DataFrame(raw)
D0 = pd.read_csv(FC + "states_all.csv"); sc = D0[D0.src == "alpha0.5_phiscan"].copy()
mg = sc.merge(R, on=["label", "phi", "beta"], how="outer", indicator=True)
CHK["phiscan_states"] = dict(n_raw=len(R), n_table=len(sc), all_matched=bool((mg._merge == "both").all()),
    max_abs_dlog10_sigmaY=float(np.nanmax(np.abs(np.log10(mg.sigmaY) - np.log10(mg.sy)))), max_abs_dx=float(np.nanmax(np.abs(mg.x_x - mg.x_y))),
    max_abs_dLambda=float(np.nanmax(np.abs(mg.Lambda_x - mg.Lambda_y))), acceptance_identical=bool((mg.yield_comp == mg.yc).all()),
    max_rel_dlow=float(np.nanmax(np.abs(mg.sig_low / mg.low - 1))), lowest_rate=float(R.g0.max()))
sc = sc.sort_values(["label", "beta", "phi"])
def contiguous(d):
    d = d.sort_values("phi"); y = d.yield_comp.values; k = len(y)
    while k > 0 and y[k - 1]: k -= 1
    return d.iloc[k:], d.iloc[:k]
PAIRS = [(0.50, 2.00), (0.67, 1.49), (0.83, 1.20)]
TS_ = [1.0, 0.52, 0.06]                                            # darkest = most asymmetric (largest Lambda)
LAMS = [Lam(0.5, bL) for bL, _ in PAIRS]
CHK["Lambda_pairs"] = [[bL, bS, Lam(0.5, bL), Lam(0.5, bS)] for bL, bS in PAIRS]

# ---------------- figure ----------------
fig = plt.figure(figsize=(FW / 25.4, FH / 25.4))
def ax_mm(x, y, w, h, **kw): return fig.add_axes([x / FW, y / FH, w / FW, h / FH], **kw)
def T(x, y, s, **kw): return fig.text(x / FW, y / FH, s, **kw)
def letter(x, y, s): T(x, y, r"$\mathbf{%s}$" % s, fontsize=FSs + 0.5, va="top", ha="left", color=INK)
def logminor(ax, which="both"):
    for a in ([ax.xaxis, ax.yaxis] if which == "both" else [getattr(ax, which + "axis")]):
        a.set_minor_locator(mpl.ticker.LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=20))
        a.set_minor_formatter(mpl.ticker.NullFormatter())
def pow10(ax, which, exps):
    getattr(ax, "set_%sticks" % which)([10.0 ** e for e in exps]); getattr(ax, "set_%sticklabels" % which)([r"$10^{%d}$" % e for e in exps])
def pts(ax, x, y, e, mk, c, mfc, ms, zo=3, mew=0.7):
    ax.errorbar(x, y, yerr=e, fmt=mk, ms=ms, mfc=mfc, mec=c, mew=mew, ecolor=c, zorder=zo, ls="none", **EB)
def floor_line(ax, x0, x1, label_x=None, ha="right", above=False):
    ax.plot([x0, x1], [FLOOR, FLOOR], color="0.55", lw=0.5, ls=(0, (3, 2)), zorder=1)
    if label_x is not None: ax.text(label_x, FLOOR * (1.12 if above else 0.88), "floor", fontsize=ASs - 0.9, color="0.45", ha=ha, va="bottom" if above else "top")

XL, XR, AW, H, R1, R2 = 15.0, 106.0, 60.0, 47.0, 70.0, 11.5
axa, axb = ax_mm(XL, R1, AW, H), ax_mm(XR, R1, AW, H)
axc, axd = ax_mm(XL, R2, AW, H), ax_mm(XR, R2, AW, H)
for ax, L_ in zip([axa, axb, axc, axd], "abcd"):
    pos = ax.get_position(); letter(pos.x0 * FW - 13.0, pos.y1 * FH + 5.0, L_)

DROPS = []
MS = {"o": 3.6, "D": 3.2, "s": 3.4, "v": 3.9, "^": 3.9}
def series(ax, d, c, mk, mfc, tag, ms=None):
    y, f = contiguous(d)
    low = y[y.sigmaY < YMIN]                     # companion-accepted but below the plotted range -> drawn as unresolved
    if len(low): f = pd.concat([f, low]); y = y[y.sigmaY >= YMIN]
    ax.plot(y.x, y.sigmaY, "-", c=c, lw=0.7, zorder=2)
    pts(ax, y.x, y.sigmaY, np.maximum(y.sigmaY_se, y.sigmaY_boot_sd), mk, c, mfc, ms or MS[mk])
    if len(f):
        x0, y0 = y.x.iloc[0], y.sigmaY.iloc[0]
        ax.plot([x0, x0], [YMIN, y0], color=c, lw=0.8, ls=(0, (3, 2)), zorder=2, clip_on=False)
        DROPS.append(dict(series=tag, x=float(x0), phi=float(y.phi.iloc[0]), sigmaY=float(y0), n_below_range_drawn_unresolved=int(len(low))))
    return y
XX = np.linspace(-0.07, 0.065, 1500)
def curves(ax, lab=True):
    m10, m0 = master(XX, 10), master(XX, 0)
    h1, = ax.plot(XX, np.where(m10 > 0, m10, np.nan), "-", c=INK, lw=1.0, zorder=1)
    h2, = ax.plot(XX, np.where(m0 > 0, m0, np.nan), "--", c="0.5", lw=1.0, zorder=1)
    return h1, h2
def xax(ax):
    ax.set_yscale("log"); ax.set_ylim(YMIN, YMAX); pow10(ax, "y", [-5, -4, -3]); logminor(ax, "y")
    ax.set_xlim(-0.065, 0.062); ax.set_xticks([-0.05, -0.025, 0, 0.025, 0.05])
    ax.set_xticklabels([r"$-0.05$", r"$-0.025$", r"$0$", r"$0.025$", r"$0.05$"])
    ax.xaxis.set_minor_locator(mpl.ticker.MultipleLocator(0.0125))
    ax.set_xlabel(r"$x=\phi-\phi_J^{\mathrm{ath}}(\Lambda)$", labelpad=1); ax.set_ylabel(r"$\sigma_Y$", labelpad=1)

# ---------- a: uniform references ----------
h1, h2 = curves(axa); xax(axa); floor_line(axa, -0.065, 0.062, label_x=-0.003, ha="right")
ha = []
for (bL, bS), t, L in zip(PAIRS, TS_, LAMS):
    cA = shade("Greys", t); cP = mpl.colormaps["Greys"](0.30 + 0.40 * t)
    series(axa, sc[(sc.label == "passive") & np.isclose(sc.beta, bL)], cP, "s", cP, "passive b=%.2f" % bL)
    series(axa, sc[(sc.label == "fully_active") & np.isclose(sc.beta, bL)], cA, "D", "white", "all active b=%.2f" % bL)
    ha.append((Line2D([], [], marker="D", ms=MS["D"], mfc="white", mec=cA, mew=0.7, ls=""), Line2D([], [], marker="s", ms=MS["s"], mfc=cP, mec=cP, mew=0.7, ls="")))
l1 = axa.legend([h1, h2], [r"$\mathrm{Pe}=10$ (companion)", r"$\mathrm{Pe}=0$ (companion)"], loc="upper left", fontsize=ASs - 0.6, handlelength=1.8, borderaxespad=0.4)
axa.add_artist(l1)
axa.legend(ha, [r"$\Lambda=%.2f$" % L for L in LAMS], loc="upper left", bbox_to_anchor=(0.0, 0.80), fontsize=ASs - 0.6, handlelength=1.6, borderaxespad=0.4,
           title="all active / passive", title_fontsize=ASs - 0.6, **TUP)._legend_box.align = "left"

# ---------- b: selective conjugates ----------
h1, h2 = curves(axb); xax(axb); floor_line(axb, -0.065, 0.062, label_x=-0.003, ha="right")
sLA = json.load(open(FC + "branch_results.json"))["branch"]["large_active"]["single_shift"]
ms_ = master(XX - sLA, 10); h3, = axb.plot(XX, np.where(ms_ > 0, ms_, np.nan), ":", c=C_LA, lw=1.1, zorder=1)
hb_ = []
for (bL, bS), t, mk in zip(PAIRS, TS_, ["o", "v", "^"]):
    cL, cS = shade("Reds", t), shade("Blues", t)
    series(axb, sc[(sc.label == "large_active") & np.isclose(sc.beta, bL)], cL, mk, "white", "LA b=%.2f" % bL)
    series(axb, sc[(sc.label == "small_active") & np.isclose(sc.beta, bS)], cS, mk, cS, "SA b=%.2f" % bS)
    hb_.append((Line2D([], [], marker=mk, ms=MS[mk], mfc="white", mec=cL, mew=0.7, ls=""), Line2D([], [], marker=mk, ms=MS[mk], mfc=cS, mec=cS, mew=0.7, ls="")))
l1 = axb.legend([h1, h2, h3], [r"$\mathrm{Pe}=10$ (companion)", r"$\mathrm{Pe}=0$ (companion)", r"$\mathrm{Pe}=10$, shifted by $s=%.3f$" % sLA],
                loc="upper left", fontsize=ASs - 0.6, handlelength=1.8, borderaxespad=0.4)
axb.add_artist(l1)
axb.legend(hb_, [r"$\beta=%.2f\,/\,%.2f$" % p for p in PAIRS], loc="upper left", bbox_to_anchor=(0.0, 0.73), fontsize=ASs - 0.6, handlelength=1.6, borderaxespad=0.4,
           title="large / small active", title_fontsize=ASs - 0.6, **TUP)._legend_box.align = "left"

# ---------- c: member onset shifts ----------
S = pd.read_csv(FC + "member_shifts.csv"); BR = json.load(open(FC + "branch_results.json"))["branch"]
def loss_s(s, x, sy, w, Pe):
    p = master(x - s, Pe)
    return np.sum(np.where(p > 0, ((np.log(sy) - np.log(np.maximum(p, 1e-300))) * w) ** 2, (np.log(sy / 1e-7) * w) ** 2 + 50))
def fit_shift(x, sy, w, Pe):
    grid = np.linspace(-0.08, 0.08, 801); L = [loss_s(s, x, sy, w, Pe) for s in grid]; s0 = grid[int(np.argmin(L))]
    return minimize_scalar(loss_s, bounds=(s0 - 2e-4, s0 + 2e-4), args=(x, sy, w, Pe), method="bounded").x
dmax = 0.0
for _, r in S.iterrows():
    d = sc[(sc.label == r.alloc) & np.isclose(sc.beta, r.beta)]; y, _ = contiguous(d)
    w = (1 / np.maximum(np.maximum(y.sigmaY_se, y.sigmaY_boot_sd) / y.sigmaY, 0.05)).values
    dmax = max(dmax, abs(fit_shift(y.x.values, y.sigmaY.values, w, int(r.Pe_curve)) - r["shift"]))
CHK["member_shift_refit_max_abs_diff"] = dmax
def lin_fit(lab, Pe):
    Y = pd.concat([contiguous(d)[0] for _, d in sc[sc.label == lab].groupby("beta")])
    x, sy, L = Y.x.values, Y.sigmaY.values, Y.Lambda.values; w = (1 / np.maximum(np.maximum(Y.sigmaY_se, Y.sigmaY_boot_sd) / sy, 0.05)).values
    l2 = lambda q: loss_s(0, x - (q[0] + q[1] * (L - 0.3)), sy, w, Pe)
    return min((minimize(l2, [s0, 0], method="Nelder-Mead") for s0 in np.linspace(-0.03, 0.02, 26)), key=lambda r: r.fun).x
CHK["branch_lin_refit"] = {lab: dict(refit=list(map(float, lin_fit(lab, 10))), stored=[BR[lab]["lin_s0_at_L0p3"], BR[lab]["lin_slope_dS_dLambda"]]) for lab in ("large_active", "small_active")}
axc.axhline(0, color="0.55", lw=0.5, ls=":", zorder=1)
hc = []
for lab, Pe, c, mk, mfc, txt in [("passive", 0, C_PAS, "s", C_PAS, r"passive ($\mathrm{Pe}=0$ curve)"), ("fully_active", 10, INK, "D", "white", "all active"),
                                  ("large_active", 10, C_LA, "o", "white", "large active"), ("small_active", 10, C_SA, "o", C_SA, "small active")]:
    s = S[(S.alloc == lab) & (S.Pe_curve == Pe)]
    pts(axc, s.Lambda, s["shift"], s.shift_sd, mk, c, mfc, MS[mk], zo=3 if lab in ("large_active", "small_active") else 2.5)
    if lab in ("large_active", "small_active"):
        q = BR[lab]; LL = np.linspace(0.165, 0.44, 10); axc.plot(LL, q["lin_s0_at_L0p3"] + q["lin_slope_dS_dLambda"] * (LL - 0.3), "-", c=c, lw=0.8, zorder=2)
    hc.append(Line2D([], [], marker=mk, ms=MS[mk], mfc=mfc, mec=c, mew=0.7, ls=""))
axc.set_xlim(0.16, 0.445); axc.set_ylim(-0.0215, 0.0085)   # v61: LA shifts reach -0.016 (error bars to -0.0185)
axc.set_xticks([0.2, 0.3, 0.4]); axc.set_xticklabels([r"$0.2$", r"$0.3$", r"$0.4$"]); axc.xaxis.set_minor_locator(mpl.ticker.MultipleLocator(0.05))
axc.set_yticks([-0.02, -0.015, -0.01, -0.005, 0, 0.005]); axc.set_yticklabels([r"$-0.020$", r"$-0.015$", r"$-0.010$", r"$-0.005$", r"$0$", r"$0.005$"])
axc.yaxis.set_minor_locator(mpl.ticker.MultipleLocator(0.0025))
axc.set_xlabel(r"$\Lambda=\delta+\mathcal{S}_R\delta^2$", labelpad=1); axc.set_ylabel(r"onset shift $s$", labelpad=1)
axc.tick_params(axis="y", which="both", right=False)
axc.legend(hc, [h for h in [r"passive ($\mathrm{Pe}=0$ curve)", "all active", "large active", "small active"]], loc="upper left", ncol=2, fontsize=ASs - 0.6,   # moved: lower left now holds the LA points
           handlelength=1.0, columnspacing=0.8, borderaxespad=0.3)
f_s2p = lambda s: np.array([hill_inv(v) if np.isfinite(v) else np.nan for v in np.atleast_1d(TS3[10][1] + s)]).reshape(np.shape(s))
f_p2s = lambda p: hill(np.asarray(p, float)) - TS3[10][1]
sec = axc.secondary_yaxis("right", functions=(f_s2p, f_p2s)); sec.set_ticks([6, 7, 8, 9, 10, 11])
sec.set_yticklabels([r"$%d$" % v for v in [6, 7, 8, 9, 10, 11]]); sec.set_ylabel(r"$\mathrm{Pe}_{\mathrm{eff}}$", labelpad=2, fontsize=FSs)
sec.tick_params(direction="in", labelsize=LSs, length=2.5, width=0.5)
sec.yaxis.set_minor_locator(mpl.ticker.NullLocator())
CHK["Pe_eff_axis_check"] = {str(p): float(f_s2p(f_p2s(p))) for p in [6, 7, 8, 9, 10, 11]}

# ---------- d: conjugate pairs at phi = 0.69 ----------
rows = G.collect_fixed_phi(); SYg = {(round(r["alpha"], 2), round(r["beta"], 2)): r["sigma_Y_raw"] for r in rows}
BSg = [0.5, 0.54, 0.58, 0.62, 0.67, 0.72, 0.77, 0.83, 0.9, 0.96, 1.04, 1.12, 1.2, 1.29, 1.39, 1.49, 1.61, 1.73, 1.86, 2.0]
def lowfx(a, b):
    d = np.genfromtxt(os.path.join(ROOT, "Fixed_phi", "shear_stress", "shear_stress_nr_%.2f_beta_%.2f.csv" % (a, b)), delimiter=",", names=True)
    i = int(np.argmin(np.abs(np.log10(d["shear_rate"]) + 6))); assert abs(np.log10(d["shear_rate"][i]) + 6) < 1e-9
    return float(d["sigma_xy_mean"][i]), float(d["sigma_xy_sem"][i])
pr = []
for a in [round(0.1 * i, 1) for i in range(1, 10)]:
    for bL in [b for b in BSg if b < 1]:
        bS = [b for b in BSg if b > 1][int(np.argmin([abs(b - 1 / bL) for b in BSg if b > 1]))]; aS = round(1 - a, 1)
        lL, eL = lowfx(a, bL); lS, eS = lowfx(aS, bS)
        pr.append(dict(alpha_LA=a, beta_LA=bL, alpha_SA=aS, beta_SA=bS, low_LA=lL, se_LA=eL, low_SA=lS, se_SA=eS,
                       yL=bool(np.isfinite(SYg[(a, bL)])), yS=bool(np.isfinite(SYg[(aS, bS)])), dL=abs(Lam(a, bL) - Lam(aS, bS))))
PP = pd.DataFrame(pr); PP["ratio"] = PP.low_LA / PP.low_SA
old = pd.read_csv(FC + "conjugate_pairs_phi069.csv")
mm = PP.merge(old, on=["alpha_LA", "beta_LA", "alpha_SA", "beta_SA"])
CHK["pairs"] = dict(n=len(PP), n_matched_table=len(mm), max_rel_d_low=float(max(np.abs(mm.low_LA_x / mm.low_LA_y - 1).max(), np.abs(mm.low_SA_x / mm.low_SA_y - 1).max())),
    max_dLambda_conjugates=float(PP.dL.max()), n_LA_gt_1p1=int((PP.ratio > 1.1).sum()), n_LA_gt_2=int((PP.ratio > 2).sum()), max_ratio=float(PP.ratio.max()),
    max_ratio_pair=PP.loc[PP.ratio.idxmax(), ["alpha_LA", "beta_LA"]].to_dict(), n_SA_higher=int((PP.ratio < 1).sum()), max_inverse_ratio=float((1 / PP.ratio).max()),
    n_SA_higher_alphaLA_ge_0p7=int(((PP.ratio < 1) & (PP.alpha_LA >= 0.7)).sum()),
    n_only_LA_resolved=int((PP.yL & ~PP.yS).sum()), n_only_SA_resolved=int((~PP.yL & PP.yS).sum()), n_both=int((PP.yL & PP.yS).sum()),
    n_SA_below_floor=int((PP.low_SA < FLOOR).sum()), n_LA_below_floor=int((PP.low_LA < FLOOR).sum()),
    low_range=[float(min(PP.low_LA.min(), PP.low_SA.min())), float(max(PP.low_LA.max(), PP.low_SA.max()))])
lim = [1e-6, 6e-3]
axd.plot(lim, lim, ls=(0, (4, 2)), c=INK, lw=0.7, zorder=1)
axd.plot(lim, [FLOOR] * 2, color="0.55", lw=0.5, ls=(0, (3, 2)), zorder=1); axd.plot([FLOOR] * 2, lim, color="0.55", lw=0.5, ls=(0, (3, 2)), zorder=1)
axd.text(1.25e-6, FLOOR * 1.12, "floor", fontsize=ASs - 0.9, color="0.45", ha="left", va="bottom")
cmap = mpl.colors.LinearSegmentedColormap.from_list("redsh", [shade("Reds", 0.0), shade("Reds", 1.0)])
norm = mpl.colors.Normalize(0.1, 0.9)
for yS_, mfc in [(True, None), (False, "white")]:
    q = PP[PP.yS == yS_]; cols = [cmap(norm(a)) for a in q.alpha_LA]
    axd.scatter(q.low_LA, q.low_SA, s=11, marker="o", facecolors=cols if mfc is None else "white", edgecolors=cols, linewidths=0.7, zorder=3)
SIc = []
ST = os.path.join(ROOT, "stokes") + "/"
for conv, mk, lab, fn in [("equal_force", "o", r"equal force", None), ("stokes_fixed_v0", "D", r"Stokes, fixed $v_0$", "alpha0.50_phi0.69_fixed_v0.csv"),
                          ("stokes_fixed_Pei", "s", r"Stokes, fixed $\mathrm{Pe}_i$", "alpha0.50_phi0.69_species_pe.csv")]:
    if fn is None: xL, yS = lowfx(0.5, 0.5)[0], lowfx(0.5, 2.0)[0]
    else:
        d = pd.read_csv(ST + fn); gmin = d.shear_rate.min(); assert abs(np.log10(gmin) + 6) < 1e-9
        xL = float(d[(d.beta == 0.5) & (d.shear_rate == gmin)].sigma.iloc[0]); yS = float(d[(d.beta == 2.0) & (d.shear_rate == gmin)].sigma.iloc[0])
    SIc.append(dict(conv=conv, low_LA=xL, low_SA=yS, ratio=xL / yS))
    axd.plot(xL, yS, mk, mfc="none", mec=INK, mew=0.9, ms={"o": 6.5, "D": 5.6, "s": 6.0}[mk], zorder=4, label=lab)
CHK["systemI"] = SIc
sI = pd.read_csv(FC + "systemI_conventions.csv")
CHK["systemI_table_max_rel_diff"] = float(max(abs(r["low_LA"] / sI[(sI.conv == r["conv"]) & (sI.beta == 0.5)].sig_low.iloc[0] - 1) + abs(r["low_SA"] / sI[(sI.conv == r["conv"]) & (sI.beta == 2.0)].sig_low.iloc[0] - 1) for r in SIc))
CHK["systemI_yield"] = sI[["conv", "beta", "sigmaY", "yield_comp", "yield_ours"]].to_dict("records")
axd.set_xscale("log"); axd.set_yscale("log"); axd.set_xlim(lim); axd.set_ylim(lim); logminor(axd)
pow10(axd, "x", [-6, -5, -4, -3]); pow10(axd, "y", [-6, -5, -4, -3])

axd.set_xlabel(r"large-active member $\langle\sigma_{xy}\rangle\ (\dot\gamma=10^{-6})$", labelpad=1)
axd.set_ylabel(r"small-active member $\langle\sigma_{xy}\rangle$", labelpad=1)
lgS = axd.legend(loc="upper left", fontsize=ASs - 0.6, handlelength=1.0, borderaxespad=0.4, title=r"System I", title_fontsize=ASs - 0.6)
lgS._legend_box.align = "left"; axd.add_artist(lgS)
axd.text(1.6e-5, 2.1e-5, "equal stress", rotation=45, rotation_mode="anchor", fontsize=ASs - 0.9, color=INK, ha="left", va="bottom")
cax = axd.inset_axes([0.925, 0.06, 0.03, 0.29])
cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="vertical", ticks=[0.1, 0.5, 0.9])
cb.ax.tick_params(labelsize=ASs - 0.9, direction="in", length=1.5, width=0.4, pad=1.5, left=True, labelleft=True, right=False, labelright=False); cb.outline.set_linewidth(0.4)
cb.ax.set_yticklabels([r"$0.1$", r"$0.5$", r"$0.9$"]); cb.ax.set_title(r"$\alpha_{\mathrm{LA}}$", fontsize=ASs - 0.6, pad=3)
hl = [Line2D([], [], marker="o", ms=3.4, mfc=shade("Reds", 0.6), mec=shade("Reds", 0.6), mew=0.7, ls=""), Line2D([], [], marker="o", ms=3.4, mfc="white", mec=shade("Reds", 0.6), mew=0.7, ls="")]
# filled / open (both members vs only the large-active member have a resolved sigma_Y) is stated in the caption

for ax in [axa, axb, axc, axd]: ax.tick_params(which="both", labelsize=LSs)
fig.savefig("edfig3_final.pdf"); fig.savefig("edfig3_final.png", dpi=600); fig.savefig("edfig3_final_preview.png", dpi=200)

# ---------------- checks against the text ----------------
RM = json.load(open(FC + "refs_metrics.json"))
mem = lambda lab, Pe: S[(S.alloc == lab) & (S.Pe_curve == Pe)]
cp = pd.read_csv(FC + "conjugate_shift_pairs.csv")
CHK["drops"] = DROPS
CHK["refs"] = dict(passive_med_abs_dlog10=float(RM["v61/passive/pred_Pe0"]["med_abs_log10"]), fa_med_abs_dlog10=float(RM["v61/fully_active/pred_Pe10"]["med_abs_log10"]),
    passive_shift_range=[float(mem("passive", 0)["shift"].min()), float(mem("passive", 0)["shift"].max())],
    fa_shift_range=[float(mem("fully_active", 10)["shift"].min()), float(mem("fully_active", 10)["shift"].max())],
    n_yield_passive=int(RM["v61/passive/pred_Pe0"]["n_yield"]), n_yield_fa=int(RM["v61/fully_active/pred_Pe10"]["n_yield"]))
CHK["LA_branch"] = dict(s_L03=BR["large_active"]["lin_s0_at_L0p3"], sd=BR["large_active"]["lin_s0_sd"], slope=BR["large_active"]["lin_slope_dS_dLambda"], slope_sd=BR["large_active"]["lin_slope_sd"],
    single=sLA, member_range=[float(mem("large_active", 10)["shift"].min()), float(mem("large_active", 10)["shift"].max())],
    Pe_eff_range=[float(mem("large_active", 10).Pe_eff.min()), float(mem("large_active", 10).Pe_eff.max())])
CHK["SA_branch"] = dict(s_L03=BR["small_active"]["lin_s0_at_L0p3"], sd=BR["small_active"]["lin_s0_sd"], slope=BR["small_active"]["lin_slope_dS_dLambda"], slope_sd=BR["small_active"]["lin_slope_sd"],
    s_beta104=float(mem("small_active", 10).query("beta==1.04")["shift"].iloc[0]), s_beta2=float(mem("small_active", 10).query("beta==2.0")["shift"].iloc[0]),
    Pe_eff_range=[float(mem("small_active", 10).Pe_eff.min()), float(mem("small_active", 10).Pe_eff.max())])
CHK["conj_ds_beta2"] = [float(cp.ds.iloc[0]), float(cp.ds_sd.iloc[0])]
CHK["n_members"] = {f"{lab}_Pe{Pe}": int(len(mem(lab, Pe))) for lab, Pe in [("passive", 0), ("fully_active", 10), ("large_active", 10), ("small_active", 10)]}
CHK["phi_ranges"] = {lab: [float(sc[sc.label == lab].phi.min()), float(sc[sc.label == lab].phi.max())] for lab in ["passive", "fully_active", "large_active", "small_active"]}
CHK["companion_accepted_below_floor_plotted"] = int(sum(1 for lab in ["passive", "fully_active", "large_active", "small_active"] for b in sc[sc.label == lab].beta.unique()
    if any(np.isclose(b, [p[0] for p in PAIRS] + [p[1] for p in PAIRS])) for v in contiguous(sc[(sc.label == lab) & np.isclose(sc.beta, b)])[0].sigmaY if YMIN <= v < FLOOR))
tex = open(os.environ["MAIN_TEX"]).read() if os.environ.get("MAIN_TEX") and os.path.exists(os.environ["MAIN_TEX"]) else ""
C = CHK
CHK["main_tex_claims"] = {
    "median deviations 0.02 and 0.04 decades": "$0.02$ and $0.04$ decades" in tex and round(C["refs"]["passive_med_abs_dlog10"], 2) == 0.02 and round(C["refs"]["fa_med_abs_dlog10"], 2) == 0.04,
    "onset shifts below 0.004": "below $0.004$" in tex and max(abs(v) for v in C["refs"]["passive_shift_range"] + C["refs"]["fa_shift_range"]) < 0.004,
    "s=-0.011+-0.0004": "$s=-0.011\\pm0.0004$" in tex and round(C["LA_branch"]["s_L03"], 3) == -0.011 and round(C["LA_branch"]["sd"], 4) == 0.0004,
    "LA shift independent of Lambda (slope within 2 sd of 0)": abs(C["LA_branch"]["slope"]) < 2 * C["LA_branch"]["slope_sd"],
    "SA from -0.009 at beta~1 to zero at beta=2": "$-0.009$" in tex and round(C["SA_branch"]["s_beta104"], 3) == -0.009 and abs(C["SA_branch"]["s_beta2"]) < 0.0015,
    "onsets differ by 0.013+-0.003 at beta=2": "$0.013\\pm0.003$" in tex and round(C["conj_ds_beta2"][0], 3) == 0.013 and round(C["conj_ds_beta2"][1], 3) in (0.002, 0.003),
    "up to 100 times": "up to $100$ times" in tex and round(C["pairs"]["max_ratio"], -1) == 100,
    "26 of the 90 pairs only LA resolved": "$26$ of the $90$ pairs" in tex and C["pairs"]["n_only_LA_resolved"] == 26 and C["pairs"]["n"] == 90 and C["pairs"]["n_only_SA_resolved"] == 0,
    "Stokes fixed v0: SA stress above floor, LA/SA exchange sides": SIc[1]["low_SA"] > FLOOR and SIc[1]["ratio"] < 1 and SIc[0]["ratio"] > 1,
    "Stokes fixed v0 SA sigma_Y not resolved under main-text rule": not bool(sI[(sI.conv == "stokes_fixed_v0") & (sI.beta == 2.0)].yield_ours.iloc[0]),
}
json.dump(CHK, open("checks_edfig3_final.json", "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in CHK.items() if k not in ("provenance", "drops", "systemI_yield")}, indent=1, default=str))
print("drops", len(DROPS))
