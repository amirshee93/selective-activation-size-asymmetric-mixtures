"""Extended Data Fig. 1 (final).  Real data only.  Run: python3 edfig1_final.py
(writes edfig1_final.{png,pdf}, edfig1_final_preview.png, checks_edfig1_final.json)
Sources (ROOT = data/):
  ROOT/Fixed_phi/shear_stress/shear_stress_nr_{alpha:.2f}_beta_{beta:.2f}.csv : realization-mean flow curves (five realizations,
      N = 1000, phi = 0.69, Pe = 10); columns shear_rate, sigma_xy_mean, sigma_xy_sem (s.e. over realizations).
  sigma_Y: Herschel-Bulkley fit gen_r4.fit_hb to the realization-mean flow curve (gdot = 1e-6..1e-2), accepted if the
      relative standard error of sigma_Y < 25 % (identical to Fig. 2c, cross-checked against gen_r4.collect_fixed_phi).
      Error bar = least-squares standard error of sigma_Y (per-realization flow curves are not stored).
  Low-shear stress <sigma_xy>(1e-6) +- realization s.e. from the same files.
No values are interpolated; lines only join measured grid points (the line colour switches at beta = 1).
"""
import sys, os, json, re, numpy as np, matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "common"))
import gen_r4 as G
ROOT = G.ROOT

# ---------------- style: identical to fig1-4_final.py ----------------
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
SH_LA, SH_SA = "#f2d7d5", "#d6e0f0"          # Fig. 3 shading of the beta axis
FLOOR, YMIN, YMAX = 5e-5, 5e-6, 3e-3
FW, FH = 180.0, 122.0
fig = plt.figure(figsize=(FW / 25.4, FH / 25.4))
def ax_mm(x, y, w, h, **kw): return fig.add_axes([x / FW, y / FH, w / FW, h / FH], **kw)
def T(x, y, s, **kw): return fig.text(x / FW, y / FH, s, **kw)
def letter(x, y, s): T(x, y, r"$\mathbf{%s}$" % s, fontsize=FSs + 0.5, va="top", ha="left", color=INK)
def logminor(ax, which="both"):
    for a in ([ax.xaxis, ax.yaxis] if which == "both" else [getattr(ax, which + "axis")]):
        a.set_minor_locator(mpl.ticker.LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=20))
        a.set_minor_formatter(mpl.ticker.NullFormatter())
def pow10(ax, which, exps):
    getattr(ax, "set_%sticks" % which)([10.0 ** e for e in exps])
    getattr(ax, "set_%sticklabels" % which)([r"$10^{%d}$" % e for e in exps])
EB = dict(elinewidth=0.6, capsize=1.2, capthick=0.6)
CHK = {"provenance": __doc__}

# ---------------- data ----------------
ALS = [round(0.1 * i, 1) for i in range(11)]; AL = ALS[1:10]
BS = [0.5, 0.54, 0.58, 0.62, 0.67, 0.72, 0.77, 0.83, 0.9, 0.96, 1.04, 1.12, 1.2, 1.29, 1.39, 1.49, 1.61, 1.73, 1.86, 2.0]
BL = [b for b in BS if b < 1]; BH = [b for b in BS if b > 1]
def load(a, b):
    f = os.path.join(ROOT, "Fixed_phi", "shear_stress", "shear_stress_nr_%.2f_beta_%.2f.csv" % (a, b))
    d = np.genfromtxt(f, delimiter=",", names=True)
    g, s, se = d["shear_rate"], d["sigma_xy_mean"], d["sigma_xy_sem"]
    sy, k, n, rel, ok = G.fit_hb(g, s)
    res = bool(ok and sy > 0 and np.isfinite(rel) and rel < 0.25)
    i = int(np.argmin(np.abs(np.log10(g) + 6)))
    return dict(sy=sy if res else np.nan, sye=sy * rel if res else np.nan, rel=rel, sy_raw=sy, low=float(s[i]), lowe=float(se[i]),
                res=res, gmin=float(g.min()), gmax=float(g.max()), nrate=int(len(g)), g_low=float(g[i]))
D = {(a, b): load(a, b) for a in ALS for b in BS}
rows = G.collect_fixed_phi(); ref = {(round(r["alpha"], 1), round(r["beta"], 2)): r["sigma_Y_raw"] for r in rows}
mism = [k for k in D if k in ref and not ((np.isnan(D[k]["sy"]) and np.isnan(ref[k])) or abs(D[k]["sy"] - ref[k]) < 1e-12)]
CHK["crosscheck_fig2c_mismatches"] = [list(k) for k in mism]; CHK["crosscheck_fig2c_n_compared"] = int(sum(k in ref for k in D))
assert not mism

# colours: hue = which class is active (red beta<1 open / blue beta>1 filled); lightness = the parameter held fixed
def shade(cmap, t): return mpl.colormaps[cmap](0.38 + 0.62 * t)
ACOL_LA = {a: shade("Reds", (a - 0.1) / 0.8) for a in AL}; ACOL_SA = {a: shade("Blues", (a - 0.1) / 0.8) for a in AL}
AMK = dict(zip(AL, ["o", "v", "<", ">", "P", "o", "v", "<", ">"]))
BCOL = {b: shade("Reds", 1 - i / (len(BL) - 1)) for i, b in enumerate(BL)}       # darkest = most asymmetric
BCOL.update({b: shade("Blues", i / (len(BH) - 1)) for i, b in enumerate(BH)})
MSZ = {"o": 3.6, "v": 3.9, "<": 3.9, ">": 3.9, "P": 4.1, "s": 3.6, "D": 3.2}
DROPS = []

# ---------------- layout (mm), as Fig. 4 ----------------
X0 = [14.5, 74.5, 134.5]; AW = 43.5; H = 38.0; R1 = 69.5; R2 = 13.5
axa, axb, axc = [ax_mm(x, R1, AW, H) for x in X0]
axd, axe, axf = [ax_mm(x, R2, AW, H) for x in X0]
for ax, L_ in zip([axa, axb, axc, axd, axe, axf], "abcdef"):
    pos = ax.get_position(); letter(pos.x0 * FW - 13.0, pos.y1 * FH + 5.0, L_)

def beta_x(ax, lab=True):
    ax.axvspan(0.5 / 1.06, 1.0, color=SH_LA, alpha=0.55, lw=0, zorder=0); ax.axvspan(1.0, 2.0 * 1.06, color=SH_SA, alpha=0.55, lw=0, zorder=0)
    ax.axvline(1.0, color="0.55", lw=0.5, ls=":", zorder=1)
    ax.set_xscale("log"); ax.set_xlim(0.5 / 1.06, 2.0 * 1.06)
    ax.set_xticks([0.5, 0.7, 1, 1.4, 2]); ax.set_xticklabels([r"$0.5$", r"$0.7$", r"$1.0$", r"$1.4$", r"$2.0$"]); ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xlabel(r"$\beta=R_p/R_a$", labelpad=1)
    ax.text(0.04, 0.955, "large active", color=C_LA, fontsize=ASs, transform=ax.transAxes, va="top")
    ax.text(0.965, 0.955, "small active", color=C_SA, fontsize=ASs, transform=ax.transAxes, va="top", ha="right")
def alpha_x(ax):
    ax.set_xlim(0.05, 0.95); ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9]); ax.set_xticklabels([r"$%.1f$" % v for v in (0.1, 0.3, 0.5, 0.7, 0.9)])
    ax.xaxis.set_minor_locator(mpl.ticker.FixedLocator([0.2, 0.4, 0.6, 0.8]))
    ax.set_xlabel(r"$\alpha=N_a/N$", labelpad=1)
def floor_line(ax, x0, x1, label_x=None, ha="right", above=False):
    ax.plot([x0, x1], [FLOOR, FLOOR], color="0.55", lw=0.5, ls=(0, (3, 2)), zorder=1)
    if label_x is not None: ax.text(label_x, FLOOR * (1.12 if above else 0.88), "floor", fontsize=ASs - 0.9, color="0.45", ha=ha, va="bottom" if above else "top")
def sy_y(ax):
    ax.set_yscale("log"); ax.set_ylim(YMIN, YMAX); pow10(ax, "y", [-5, -4, -3]); logminor(ax, "y")
    ax.set_ylabel(r"$\sigma_Y$", labelpad=1)
def low_y(ax):
    ax.set_yscale("log"); ax.set_ylim(1.5e-6, 8e-3); pow10(ax, "y", [-5, -4, -3]); logminor(ax, "y")
    ax.set_ylabel(r"$\langle\sigma_{xy}\rangle\ (\dot\gamma=10^{-6})$", labelpad=1)

def pts(ax, x, y, e, mk, c, mfc, ms, zo=3):
    ax.errorbar(x, y, yerr=e, fmt=mk, ms=ms, mfc=mfc, mec=c, mew=0.7, ecolor=c, zorder=zo, ls="none", **EB)
def drops(ax, xs, y, cols, tag):
    nr = ~np.isfinite(y)
    for i in np.where(~nr)[0]:
        if (i > 0 and nr[i - 1]) or (i < len(xs) - 1 and nr[i + 1]):
            ax.plot([xs[i], xs[i]], [YMIN, y[i]], color=cols[i], lw=0.8, ls=(0, (3, 2)), zorder=2, clip_on=False)
            DROPS.append(dict(series=tag, x=float(xs[i]), sigmaY=float(y[i])))
def split_line(ax, xs, y, cL, cS, lw=0.8):
    """join measured points; colour switches where the segment crosses beta=1 (log midpoint used only for the colour change)"""
    xs = np.asarray(xs); y = np.asarray(y)
    for i in range(len(xs) - 1):
        if not (np.isfinite(y[i]) and np.isfinite(y[i + 1])): continue
        if xs[i] < 1 < xs[i + 1]:
            t = (0 - np.log(xs[i])) / (np.log(xs[i + 1]) - np.log(xs[i])); ym = np.exp(np.log(y[i]) + t * (np.log(y[i + 1]) - np.log(y[i])))
            ax.plot([xs[i], 1], [y[i], ym], color=cL, lw=lw, zorder=2); ax.plot([1, xs[i + 1]], [ym, y[i + 1]], color=cS, lw=lw, zorder=2)
        else:
            ax.plot(xs[i:i + 2], y[i:i + 2], color=cL if xs[i + 1] < 1 else cS, lw=lw, zorder=2)

def beta_series(ax, a, key):
    y = np.array([D[(a, b)][key] for b in BS]); e = np.array([D[(a, b)][key + "e" if key == "low" else "sye"] for b in BS])
    xs = np.array(BS); mk = AMK[a]; cL, cS = ACOL_LA[a], ACOL_SA[a]
    split_line(ax, xs, y, cL, cS)
    L = xs < 1; ok = np.isfinite(y)
    pts(ax, xs[L & ok], y[L & ok], e[L & ok], mk, cL, "white", MSZ[mk])
    pts(ax, xs[~L & ok], y[~L & ok], e[~L & ok], mk, cS, cS, MSZ[mk])
    if key == "sy": drops(ax, xs, y, [cL if x < 1 else cS for x in xs], "alpha=%.1f" % a)
    return (Line2D([], [], marker=mk, ms=MSZ[mk], mfc="white", mec=cL, mew=0.7, ls=""), Line2D([], [], marker=mk, ms=MSZ[mk], mfc=cS, mec=cS, mew=0.7, ls=""))
def ref_series(ax, a, key):
    c, mk, mfc = (C_PAS, "s", C_PAS) if a == 0 else (INK, "D", "white")
    y = np.array([D[(a, b)][key] for b in BS]); e = np.array([D[(a, b)]["lowe" if key == "low" else "sye"] for b in BS])
    ax.plot(BS, y, color=c, lw=0.7, ls=(0, (3, 1.5)), zorder=2)
    pts(ax, BS, y, e, mk, c, mfc, MSZ[mk], zo=2.5)
    return Line2D([], [], marker=mk, ms=MSZ[mk], mfc=mfc, mec=c, mew=0.7, ls=(0, (3, 1.5)), color=c, lw=0.7)

TUP = dict(handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)})
# ---------------- a, b: sigma_Y vs beta at fixed alpha ----------------
for ax, grp in [(axa, AL[:5]), (axb, AL[5:])]:
    beta_x(ax); sy_y(ax); floor_line(ax, 0.47, 2.12, label_x=2.05, ha="right")
    hs = [beta_series(ax, a, "sy") for a in grp]; labs = [r"$%.1f$" % a for a in grp]
    if ax is axb:
        hs += [ref_series(ax, 0.0, "sy"), ref_series(ax, 1.0, "sy")]; labs += [r"$0$ (passive)", r"$1$ (all active)"]
    ax.legend(hs, labs, loc="lower left", ncol=3 if ax is axa else 2, bbox_to_anchor=(0.0, 0.0), fontsize=ASs - 0.6, handlelength=1.5 if ax is axa else 1.6,
              columnspacing=0.6, borderaxespad=0.3, title=r"$\alpha$", title_fontsize=ASs, **TUP)._legend_box.align = "left"
# ---------------- c: low-shear stress vs beta, all alpha ----------------
beta_x(axc); low_y(axc); floor_line(axc, 0.47, 2.12, label_x=0.52, ha="left", above=True)
for a in AL:
    y = np.array([D[(a, b)]["low"] for b in BS]); e = np.array([D[(a, b)]["lowe"] for b in BS]); xs = np.array(BS); L = xs < 1
    split_line(axc, xs, y, ACOL_LA[a], ACOL_SA[a], lw=0.7)
    pts(axc, xs[L], y[L], e[L], "o", ACOL_LA[a], "white", 2.8); pts(axc, xs[~L], y[~L], e[~L], "o", ACOL_SA[a], ACOL_SA[a], 2.8)
hp, hA = ref_series(axc, 0.0, "low"), ref_series(axc, 1.0, "low")
axc.legend([hp, hA], [r"$\alpha=0$", r"$\alpha=1$"], loc="lower left", bbox_to_anchor=(0.0, 0.0), fontsize=ASs - 0.6, handlelength=1.6, borderaxespad=0.3)
# discrete alpha bars (red row: large active; blue row: small active)
def bars(x, y, w, cols_top, cols_bot, ticks, labels, title, tleft=False):
    n = len(cols_top); h = 1.5
    cols_bot = list(cols_bot) + [cols_bot[-1]] * (n - len(cols_bot))
    for j, (ct, cb_) in enumerate(zip(cols_top, cols_bot)):
        ov.add_patch(mpl.patches.Rectangle((x + j * w / n, y + h), w / n, h, color=ct, lw=0))
        if cb_ is not None: ov.add_patch(mpl.patches.Rectangle((x + j * w / n, y), w / n, h, color=cb_, lw=0))
    hh = 2 * h if cols_bot[0] is not None else h; y0 = y if cols_bot[0] is not None else y + h
    ov.add_patch(mpl.patches.Rectangle((x, y0), w, hh, fill=False, lw=0.4, ec="0.3"))
    for t, l in zip(ticks, labels):
        xx = x + (t + 0.5) * w / n; ov.plot([xx, xx], [y0, y0 - 0.6], color="0.3", lw=0.4)
        ov.text(xx, y0 - 0.8, l, fontsize=ASs - 1.2, ha="center", va="top")
    if tleft: ov.text(x - 0.8, y0 + hh / 2, title, fontsize=ASs, ha="right", va="center")
    else: ov.text(x + w / 2, y0 + hh + 0.5, title, fontsize=ASs, ha="center", va="bottom")
ov = fig.add_axes([0, 0, 1, 1], facecolor="none", zorder=20); ov.set_axis_off(); ov.set_xlim(0, FW); ov.set_ylim(0, FH)
CB_C = (X0[2] + 6.0, R1 + 11.0)
bars(CB_C[0], CB_C[1], 15.0, [ACOL_LA[a] for a in AL], [ACOL_SA[a] for a in AL], [0, 4, 8], [r"$0.1$", r"$0.5$", r"$0.9$"], r"$\alpha$", tleft=True)
# ---------------- d, e: sigma_Y vs alpha at fixed beta ----------------
for ax, grp, fill, side in [(axd, BL, False, "large active"), (axe, BH, True, "small active")]:
    alpha_x(ax); sy_y(ax); floor_line(ax, 0.05, 0.95, label_x=0.07, ha="left")
    for b in grp:
        c = BCOL[b]; y = np.array([D[(a, b)]["sy"] for a in AL]); e = np.array([D[(a, b)]["sye"] for a in AL]); xs = np.array(AL); ok = np.isfinite(y)
        for i in range(len(xs) - 1):
            if ok[i] and ok[i + 1]: ax.plot(xs[i:i + 2], y[i:i + 2], color=c, lw=0.8, zorder=2)
        pts(ax, xs[ok], y[ok], e[ok], "o", c, c if fill else "white", 3.4)
        drops(ax, xs, y, [c] * len(xs), "beta=%.2f" % b)
    ax.text(0.96, 0.955, side, color=C_LA if not fill else C_SA, fontsize=ASs, transform=ax.transAxes, va="top", ha="right")
bars(X0[0] + 25.0, R2 + 3.6, 13.0, [BCOL[b] for b in BL], [None], [0, 9], [r"$0.50$", r"$0.96$"], r"$\beta$")
bars(X0[1] + 25.0, R2 + 3.6, 13.0, [BCOL[b] for b in BH], [None], [0, 9], [r"$1.04$", r"$2.00$"], r"$\beta$")
# ---------------- f: low-shear stress vs alpha, conjugate size ratios ----------------
alpha_x(axf); low_y(axf); floor_line(axf, 0.05, 0.95, label_x=0.07, ha="left", above=True)
hf, lf = [], []
for b in [0.5, 0.58, 0.67, 2.0, 1.73, 1.49]:
    c = BCOL[b]; fill = b > 1
    y = np.array([D[(a, b)]["low"] for a in AL]); e = np.array([D[(a, b)]["lowe"] for a in AL])
    axf.plot(AL, y, color=c, lw=0.8, zorder=2); pts(axf, AL, y, e, "o", c, c if fill else "white", 3.4)
    hf.append(Line2D([], [], marker="o", ms=3.4, mfc=c if fill else "white", mec=c, mew=0.7, color=c, lw=0.8)); lf.append(r"$%.2f$" % b)
axf.legend(hf, lf, loc="lower left", ncol=2, bbox_to_anchor=(0.0, 0.0), fontsize=ASs - 0.6, handlelength=1.4, columnspacing=0.7, borderaxespad=0.3,
           title=r"$\beta$", title_fontsize=ASs)._legend_box.align = "left"

for ax in [axa, axb, axc, axd, axe, axf]: ax.tick_params(which="both", labelsize=LSs)
fig.savefig("edfig1_final.pdf"); fig.savefig("edfig1_final.png", dpi=600); fig.savefig("edfig1_final_preview.png", dpi=200)

# ---------------- checks ----------------
res = {k: v for k, v in D.items() if 0.1 <= k[0] <= 0.9}
syv = {k: v["sy"] for k, v in res.items() if v["res"]}
kmin = min(syv, key=syv.get); ksa = min((k for k in syv if k[1] > 1), key=syv.get)
CHK.update(
    n_cells=len(res), n_resolved=len(syv), n_unresolved=len(res) - len(syv),
    n_large_active_cells=sum(1 for k in res if k[1] < 1), large_active_all_resolved=all(v["res"] for k, v in res.items() if k[1] < 1),
    min_resolved=dict(value=syv[kmin], alpha=kmin[0], beta=kmin[1], over_floor=syv[kmin] / FLOOR),
    min_resolved_small_active=dict(value=syv[ksa], alpha=ksa[0], beta=ksa[1], over_floor=syv[ksa] / FLOOR),
    max_resolved=max(syv.values()),
    onset_beta_lost={str(a): min([b for b in BH if not D[(a, b)]["res"]], default=None) for a in AL},
    loss_monotonic_in_beta=all(all(not D[(a, b)]["res"] for b in BH if b >= min([bb for bb in BH if not D[(a, bb)]["res"]], default=9)) for a in AL),
    references_all_resolved={"alpha0": all(D[(0.0, b)]["res"] for b in BS), "alpha1": all(D[(1.0, b)]["res"] for b in BS)},
    unresolved_low_below_floor=sum(1 for v in res.values() if not v["res"] and v["low"] < FLOOR),
    unresolved_low_floor_to_1em4=sum(1 for v in res.values() if not v["res"] and FLOOR <= v["low"] <= 1e-4),
    unresolved_low_above_1em4=[dict(alpha=k[0], beta=k[1], low=v["low"], rel_err=v["rel"]) for k, v in res.items() if not v["res"] and v["low"] > 1e-4],
    rel_err_resolved_median_max=[float(np.median([v["rel"] for v in res.values() if v["res"]])), float(max(v["rel"] for v in res.values() if v["res"]))],
    rates=dict(gmin=sorted({v["gmin"] for v in D.values()}), gmax=sorted({v["gmax"] for v in D.values()}), nrate=sorted({v["nrate"] for v in D.values()}), g_low=sorted({v["g_low"] for v in D.values()})),
    resolved_below_floor=sum(1 for v in syv.values() if v < FLOOR),
    floor_x3_reclassified=sum(1 for v in syv.values() if v < 3 * FLOOR), floor_div3_reclassified=sum(1 for v in syv.values() if v < FLOOR / 3),
    low_alpha_beta_f={"%.2f" % b: {"%.1f" % a: [D[(a, b)]["low"], D[(a, b)]["lowe"]] for a in AL} for b in [0.5, 0.58, 0.67, 1.49, 1.73, 2.0]},
    drops=DROPS,
)
# main.tex consistency (read-only)
tex = open(os.environ["MAIN_TEX"]).read() if os.environ.get("MAIN_TEX") and os.path.exists(os.environ["MAIN_TEX"]) else ""
CHK["main_tex_claims"] = {
    "lost for alpha>=0.4 from beta=1.49--1.73": ("from $\\beta=1.49$--$1.73$" in tex) and min(v for v in CHK["onset_beta_lost"].values() if v) == 1.49 and max(v for v in CHK["onset_beta_lost"].values() if v) == 1.73 and all(CHK["onset_beta_lost"][str(a)] is None for a in (0.1, 0.2, 0.3)),
    "smallest resolved ~2e-4, four times floor": round(syv[kmin] / FLOOR) == 4,
    "26 unresolved cells": CHK["n_unresolved"] == 26 and "$26$ such cells" in tex,
    "eight with low>1e-4": len(CHK["unresolved_low_above_1em4"]) == 8 and "eight of the $26$" in tex,
    "14 below floor": CHK["unresolved_low_below_floor"] == 14 and "$14$ lie below the floor" in tex,
}
json.dump(CHK, open("checks_edfig1_final.json", "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in CHK.items() if k not in ("provenance", "low_alpha_beta_f", "drops")}, indent=1, default=str))
print("drops", len(DROPS))
