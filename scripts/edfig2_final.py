"""Extended Data Fig. 2 (final).  Real data only.  Run: python3 edfig2_final.py
(writes edfig2_final.{png,pdf}, edfig2_final_preview.png, checks_edfig2_final.json)
Sources (ROOT = data/Fixed_phi):
  partial_stress/replicas_shard_*.csv : per-realization signed partial stresses sigma_a, sigma_p, sigma_tot at gdot = 1e-6
      (5 realizations per state, each the mean over the 50 configurations of the analysis window; N = 1000, phi = 0.69, Pe = 10).
  partial_stress/partial_stress_phi_0.69_Pe_10.0_alpha_*_beta_*.csv : realization means and SEM_tot (s.e. over the 250
      configurations) -> "decomposition unresolved" mask |sigma_xy| < 2 SEM_tot (Methods).
  shear_stress/shear_stress_nr_*.csv via gen_r4.collect_fixed_phi : sigma_Y (Fig. 2c / ED Fig. 1) -> yielding / flowing.
  A = (|<s_p>| - |<s_a>|)/(|<s_p>| + |<s_a>|), <.> = realization mean; bar = leave-one-realization-out jackknife s.e.
  Volume-share reference 1 - 2 phi_a/phi, phi_a/phi = alpha/(alpha + (1-alpha) beta^3).
No values are interpolated; lines join adjacent measured grid points only.
"""
import sys, os, glob, json, re, numpy as np, pandas as pd, matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "common"))
import gen_r4 as G

# ---------------- style: identical to fig1-4_final.py / edfig1_final.py ----------------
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
SH_LA, SH_SA = "#f2d7d5", "#d6e0f0"
OLIVE = "#6b705c"; FLOOR = 5e-5
EB = dict(elinewidth=0.6, capsize=1.2, capthick=0.6)
FW, FH = 180.0, 122.0
CHK = {"provenance": __doc__}

# ---------------- data (recomputed from raw) ----------------
P = os.path.join(G.ROOT, "Fixed_phi", "partial_stress")
rep = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(P, "replicas_shard_*.csv")))])
rep["alpha"] = rep.alpha.round(2); rep["beta"] = rep.beta.round(2)
assert (rep.shear == -6).all() and (rep.groupby(["alpha", "beta"]).size() == 5).all() and (rep.nframes == 50).all()
sem = {}
for f in glob.glob(os.path.join(P, "partial_stress_phi_*.csv")):
    m = re.search(r"alpha_(\d+\.\d+)_beta_(\d+\.\d+)\.csv", f); d = pd.read_csv(f)
    r = d.iloc[int(np.argmin(np.abs(np.log10(d.Shear_Rate) + 6)))]
    sem[(round(float(m[1]), 2), round(float(m[2]), 2))] = (float(r.sigma_tot), float(r.SEM_tot), float(r.Shear_Rate))
rows = G.collect_fixed_phi(); SY = {(round(r["alpha"], 2), round(r["beta"], 2)): r["sigma_Y_raw"] for r in rows}
out = []
for (a, b), d in rep.groupby(["alpha", "beta"]):
    if not (0.1 - 1e-9 <= a <= 0.9 + 1e-9): continue
    sa, sp, st = d.sigma_a.values, d.sigma_p.values, d.sigma_tot.values; n = len(sa)
    A = lambda ix: (abs(sp[ix].mean()) - abs(sa[ix].mean())) / (abs(sp[ix].mean()) + abs(sa[ix].mean()))
    full = A(np.arange(n)); jk = np.array([A(np.delete(np.arange(n), k)) for k in range(n)])
    phia = a / (a + (1 - a) * b ** 3); tot, semtot, g = sem[(a, b)]
    assert abs(tot - st.mean()) < 1e-15 and abs(np.log10(g) + 6) < 1e-9
    out.append(dict(alpha=a, beta=b, A=full, A_se=np.sqrt((n - 1) / n * ((jk - jk.mean()) ** 2).sum()), Avol=1 - 2 * phia, phia=phia,
                    tot=tot, tot_sem=semtot, sa=abs(sa.mean()), sa_se=sa.std(ddof=1) / np.sqrt(n), sp=abs(sp.mean()), sp_se=sp.std(ddof=1) / np.sqrt(n),
                    sum_err=np.abs(sa + sp - st).max(), sigY=SY[(a, b)]))
M = pd.DataFrame(out).sort_values(["alpha", "beta"]).reset_index(drop=True)
M["dec_ok"] = M.tot.abs() >= 2 * M.tot_sem; M["yld"] = np.isfinite(M.sigY); M["dev"] = M.A - M.Avol
# cross-check against the Nov20 table
old = pd.read_csv(os.path.join(G.ROOT, "partial_stress", "edfig2_data.csv")).sort_values(["alpha", "beta"]).reset_index(drop=True)
CHK["crosscheck_nov20_table"] = {c: float(np.nanmax(np.abs(M[c].values - old[c].values))) for c in ["A", "A_se", "Avol", "tot", "tot_sem", "sa", "sp", "dev"]}
CHK["crosscheck_nov20_flags_equal"] = bool((M.dec_ok.values == old.dec_ok.values).all() and (M.yld.values == old.yld.values).all())
# cross-check of yield classification against ED Fig. 1 final
e1 = json.load(open("checks_edfig1_final.json")) if os.path.exists("checks_edfig1_final.json") else None
if e1 is not None:
    CHK["crosscheck_edfig1_n_unresolved_sigY"] = [int((~M.yld).sum()), e1["n_unresolved"]]
    onset = {}
    for a in sorted(M.alpha.unique()):
        d = M[(M.alpha == a) & (M.beta > 1) & ~M.yld]; onset[str(round(a, 1))] = float(d.beta.min()) if len(d) else None
    CHK["onset_beta_lost_matches_edfig1"] = onset == e1["onset_beta_lost"]

als = [round(0.1 * i, 1) for i in range(1, 10)]; bs = np.array(sorted(M.beta.unique()))
BL = [b for b in bs if b < 1]; BH = [b for b in bs if b > 1]
def piv(col):
    Z = np.full((len(bs), len(als)), np.nan)
    for _, r in M.iterrows(): Z[np.searchsorted(bs, r.beta), int(round(r.alpha * 10)) - 1] = r[col]
    return Z
ok, yl = piv("dec_ok").astype(bool), piv("yld").astype(bool)
Z = np.where(ok, piv("A"), np.nan); Zd = np.where(ok, piv("dev"), np.nan)
ea, eb = G.edges_lin(als), G.edges_log(bs)

# ---------------- figure ----------------
fig = plt.figure(figsize=(FW / 25.4, FH / 25.4))
def ax_mm(x, y, w, h, **kw): return fig.add_axes([x / FW, y / FH, w / FW, h / FH], **kw)
def T(x, y, s, **kw): return fig.text(x / FW, y / FH, s, **kw)
def letter(x, y, s): T(x, y, r"$\mathbf{%s}$" % s, fontsize=FSs + 0.5, va="top", ha="left", color=INK)
def logminor(ax, which="both"):
    for a in ([ax.xaxis, ax.yaxis] if which == "both" else [getattr(ax, which + "axis")]):
        a.set_minor_locator(mpl.ticker.LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=20))
        a.set_minor_formatter(mpl.ticker.NullFormatter())
def shade(cmap, t): return mpl.colormaps[cmap](0.38 + 0.62 * t)
ACOL_LA = {a: shade("Reds", (a - 0.1) / 0.8) for a in als}; ACOL_SA = {a: shade("Blues", (a - 0.1) / 0.8) for a in als}
AMK = dict(zip(als, ["o", "v", "<", ">", "P", "o", "v", "<", ">"]))
MSZ = {"o": 3.6, "v": 3.9, "<": 3.9, ">": 3.9, "P": 4.1, "s": 3.6, "D": 3.2, "^": 3.9, "X": 4.0}
TUP = dict(handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)})

X0 = [14.5, 74.5, 134.5]; AW = 43.5; H = 38.0; R1 = 69.5; R2 = 13.5; MW = 35.5
axa = ax_mm(X0[0], R1, MW, H); caxa = ax_mm(X0[0] + MW + 1.2, R1, 1.8, H)
axb = ax_mm(X0[1], R1, MW, H); caxb = ax_mm(X0[1] + MW + 1.2, R1, 1.8, H)
axc = ax_mm(X0[2], R1, AW, H)
axd, axe, axf = [ax_mm(x, R2, AW, H) for x in X0]
for ax, L_ in zip([axa, axb, axc, axd, axe, axf], "abcdef"):
    pos = ax.get_position(); letter(pos.x0 * FW - 13.0, pos.y1 * FH + 5.0, L_)

def pts(ax, x, y, e, mk, c, mfc, ms, zo=3):
    ax.errorbar(x, y, yerr=e, fmt=mk, ms=ms, mfc=mfc, mec=c, mew=0.7, ecolor=c, zorder=zo, ls="none", **EB)
def beta_x(ax, lo=0.5 / 1.06, labels=True):
    ax.axvspan(lo, 1.0, color=SH_LA, alpha=0.55, lw=0, zorder=0); ax.axvspan(1.0, 2.0 * 1.06, color=SH_SA, alpha=0.55, lw=0, zorder=0)
    ax.axvline(1.0, color="0.55", lw=0.5, ls=":", zorder=1)
    ax.set_xscale("log"); ax.set_xlim(lo, 2.0 * 1.06)
    ax.set_xticks([0.5, 0.7, 1, 1.4, 2]); ax.set_xticklabels([r"$0.5$", r"$0.7$", r"$1.0$", r"$1.4$", r"$2.0$"]); ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xlabel(r"$\beta=R_p/R_a$", labelpad=1)
    if labels:
        ax.text(0.04, 0.955, "large active", color=C_LA, fontsize=ASs, transform=ax.transAxes, va="top")
        ax.text(0.965, 0.955, "small active", color=C_SA, fontsize=ASs, transform=ax.transAxes, va="top", ha="right")

# ---------------- a, b: maps ----------------
def boundary(ax):
    for j in range(len(bs)):
        for i in range(len(als)):
            if yl[j, i]: continue
            for (dj, di, xs, ys) in [(0, -1, [ea[i]] * 2, [eb[j], eb[j + 1]]), (0, 1, [ea[i + 1]] * 2, [eb[j], eb[j + 1]]),
                                     (-1, 0, [ea[i], ea[i + 1]], [eb[j]] * 2), (1, 0, [ea[i], ea[i + 1]], [eb[j + 1]] * 2)]:
                jj, ii = j + dj, i + di
                if 0 <= jj < len(bs) and 0 <= ii < len(als) and yl[jj, ii]:
                    ax.plot(xs, ys, color=INK, lw=1.4, solid_capstyle="projecting", zorder=4)
def olive_cells(ax):
    for j in range(len(bs)):
        for i in range(len(als)):
            if not ok[j, i]:
                ax.add_patch(mpl.patches.Rectangle((ea[i], eb[j]), ea[i + 1] - ea[i], eb[j + 1] - eb[j], facecolor=OLIVE, edgecolor="white",
                                                   hatch="////", lw=0, zorder=3))
mpl.rcParams["hatch.linewidth"] = 0.4
def equalvol(ax):
    aa = np.linspace(0.05, 0.95, 300); bb = (aa / (1 - aa)) ** (1 / 3); m = (bb >= eb[0]) & (bb <= eb[-1])
    ax.plot(aa[m], bb[m], color=INK, ls=(0, (3, 2)), lw=0.9, zorder=5)
def mapax(ax):
    ax.set_yscale("log"); ax.set_yticks([0.5, 0.7, 1, 1.4, 2]); ax.set_yticklabels([r"$0.5$", r"$0.7$", r"$1.0$", r"$1.4$", r"$2.0$"]); ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9]); ax.set_xticklabels([r"$%.1f$" % v for v in (0.1, 0.3, 0.5, 0.7, 0.9)])
    ax.set_xlim(ea[0], ea[-1]); ax.set_ylim(eb[0], eb[-1])
    ax.set_xlabel(r"$\alpha=N_a/N$", labelpad=1); ax.set_ylabel(r"$\beta=R_p/R_a$", labelpad=1)
    ax.tick_params(which="both", top=False, right=False, length=2.0)
cmA = mpl.colormaps["PuOr_r"]; cmD = mpl.colormaps["PiYG_r"]
im = axa.pcolormesh(ea, eb, np.ma.masked_invalid(Z), cmap=cmA, norm=TwoSlopeNorm(0, -1, 1), shading="flat", rasterized=True)
olive_cells(axa); boundary(axa); equalvol(axa); mapax(axa)
cb = fig.colorbar(im, cax=caxa, ticks=[-1, 0, 1]); cb.ax.tick_params(labelsize=LSs, direction="in", length=2.0, width=0.5); cb.outline.set_linewidth(0.5)
cb.ax.set_yticklabels([r"$-1$", r"$0$", r"$1$"]); cb.ax.set_title(r"$\mathcal{A}$", fontsize=FSs, pad=5)
im2 = axb.pcolormesh(ea, eb, np.ma.masked_invalid(Zd), cmap=cmD, norm=TwoSlopeNorm(0, -0.3, 0.3), shading="flat", rasterized=True)
olive_cells(axb); boundary(axb); equalvol(axb); mapax(axb)
cb2 = fig.colorbar(im2, cax=caxb, ticks=[-0.3, 0, 0.3], extend="both", extendfrac=0.05); cb2.ax.tick_params(labelsize=LSs, direction="in", length=2.0, width=0.5); cb2.outline.set_linewidth(0.5)
cb2.ax.set_yticklabels([r"$-0.3$", r"$0$", r"$0.3$"]); cb2.ax.set_title(r"$\Delta\mathcal{A}$", fontsize=FSs, pad=5)

# ---------------- c: A vs volume-share reference ----------------
axc.plot([-1.1, 1.1], [-1.1, 1.1], color=MUTE, lw=0.6, ls=(0, (3, 2)), zorder=1)
CL = [((M.beta < 1) & M.dec_ok, "o", "white", C_LA, "large active"),
      ((M.beta > 1) & M.yld & M.dec_ok, "o", C_SA, C_SA, r"small active, $\sigma_Y$ resolved"),
      ((M.beta > 1) & ~M.yld & M.dec_ok, "o", "white", C_SA, r"small active, no $\sigma_Y$")]
hc = []
for sel, mk, mfc, c, lab in CL:
    d = M[sel]; pts(axc, d.Avol, d.A, d.A_se, mk, c, mfc, 3.0 if mk == "o" else 3.6, zo=3 if mk == "o" else 2.5)
    hc.append(Line2D([], [], marker=mk, ms=3.4 if mk == "o" else 3.8, mfc=mfc, mec=c, mew=0.7, ls=""))
axc.set_xlim(-1.08, 1.08); axc.set_ylim(-1.15, 1.35)
axc.set_xticks([-1, -0.5, 0, 0.5, 1]); axc.set_yticks([-1, -0.5, 0, 0.5, 1])
axc.set_xticklabels([r"$-1$", "", r"$0$", "", r"$1$"]); axc.set_yticklabels([r"$-1$", "", r"$0$", "", r"$1$"])
axc.set_xlabel(r"$1-2\phi_a/\phi$", labelpad=1); axc.set_ylabel(r"$\mathcal{A}$", labelpad=1)
axc.legend(hc, [x[4] for x in CL], loc="upper left", fontsize=ASs - 0.6, handlelength=1.0, borderaxespad=0.3)

# ---------------- d: A vs beta at fixed alpha ----------------
beta_x(axd); axd.axhline(0, color="0.55", lw=0.4, zorder=1)
bb_ = np.geomspace(0.5 / 1.06, 2.0 * 1.06, 300)
hd = []
for a in [0.1, 0.3, 0.5, 0.7, 0.9]:
    d = M[(M.alpha == a) & M.dec_ok].sort_values("beta"); cL, cS = ACOL_LA[a], ACOL_SA[a]; mk = AMK[a]
    ref = 1 - 2 * a / (a + (1 - a) * bb_ ** 3)
    axd.plot(bb_[bb_ <= 1], ref[bb_ <= 1], color=cL, lw=0.7, ls=(0, (3, 2)), zorder=2); axd.plot(bb_[bb_ >= 1], ref[bb_ >= 1], color=cS, lw=0.7, ls=(0, (3, 2)), zorder=2)
    for sel, c, mfc in [(d.beta < 1, cL, "white"), ((d.beta > 1) & d.yld, cS, cS), ((d.beta > 1) & ~d.yld, cS, "white")]:
        e = d[sel]; pts(axd, e.beta, e.A, e.A_se, mk, c, mfc, MSZ[mk])
    hd.append((Line2D([], [], marker=mk, ms=MSZ[mk], mfc="white", mec=cL, mew=0.7, ls=""), Line2D([], [], marker=mk, ms=MSZ[mk], mfc=cS, mec=cS, mew=0.7, ls="")))
axd.set_ylim(-1.15, 2.0); axd.set_yticks([-1, -0.5, 0, 0.5, 1]); axd.set_yticklabels([r"$-1$", "", r"$0$", "", r"$1$"])
axd.set_ylabel(r"$\mathcal{A}$", labelpad=1)
lg = axd.legend(hd, [r"$0.1$", r"$0.3$", r"$0.5$", r"$0.7$", r"$0.9$"], loc="upper left", bbox_to_anchor=(0.0, 0.875), ncol=5, fontsize=ASs - 0.6,
                handlelength=1.35, handletextpad=0.1, columnspacing=0.3, borderaxespad=0.3, title=None, **TUP)
axd.text(0.02, 0.80, r"$\alpha$", transform=axd.transAxes, fontsize=ASs, va="top", ha="left", alpha=0)  # spacer (invisible)

# ---------------- e: deviation along beta > 1, alpha = 0.4..0.9 ----------------
axe.axvspan(1.0, 2.0 * 1.06, color=SH_SA, alpha=0.55, lw=0, zorder=0); axe.axhline(0, color="0.55", lw=0.4, zorder=1)
he = []
for a in [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    d = M[(M.alpha == a) & (M.beta > 1)].sort_values("beta").reset_index(drop=True); c = ACOL_SA[a]; mk = AMK[a]
    for i in range(len(d) - 1):   # join adjacent grid points only
        if d.dec_ok[i] and d.dec_ok[i + 1]: axe.plot(d.beta[i:i + 2], d.dev[i:i + 2], color=c, lw=0.7, zorder=2)
    for sel, mfc in [(d.dec_ok & d.yld, c), (d.dec_ok & ~d.yld, "white")]:
        e = d[sel]; pts(axe, e.beta, e.dev, e.A_se, mk, c, mfc, MSZ[mk])
    he.append(Line2D([], [], marker=mk, ms=MSZ[mk], mfc=c, mec=c, mew=0.7, color=c, lw=0.8))
axe.set_xscale("log"); axe.set_xlim(1.0, 2.0 * 1.06)
axe.set_xticks([1.04, 1.2, 1.4, 1.6, 1.8, 2.0]); axe.set_xticklabels([r"$1.04$", r"$1.2$", r"$1.4$", r"$1.6$", r"$1.8$", r"$2.0$"]); axe.xaxis.set_minor_locator(mpl.ticker.NullLocator())
axe.set_xlabel(r"$\beta=R_p/R_a$", labelpad=1); axe.set_ylabel(r"$\Delta\mathcal{A}=\mathcal{A}-(1-2\phi_a/\phi)$", labelpad=1)
axe.set_ylim(-0.3, 1.0); axe.set_yticks([-0.2, 0, 0.2, 0.4, 0.6, 0.8]); axe.set_yticklabels([r"$-0.2$", r"$0$", r"$0.2$", r"$0.4$", r"$0.6$", r"$0.8$"])
axe.legend(he, [r"$%.1f$" % a for a in [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]], loc="upper left", ncol=3, fontsize=ASs - 0.6, handlelength=1.5, columnspacing=0.6,
           borderaxespad=0.3, title=r"$\alpha$", title_fontsize=ASs)._legend_box.align = "left"
axe.text(0.965, 0.955, "small active", color=C_SA, fontsize=ASs, transform=axe.transAxes, va="top", ha="right")

# ---------------- f: |sigma_xy|, |sigma_a|, |sigma_p| at alpha = 0.5 ----------------
beta_x(axf)
axf.plot([0.47, 2.12], [FLOOR, FLOOR], color="0.55", lw=0.5, ls=(0, (3, 2)), zorder=1)
axf.text(0.97, FLOOR * 0.88, "floor", fontsize=ASs - 0.9, color="0.45", ha="right", va="top")
d = M[M.alpha == 0.5].sort_values("beta").reset_index(drop=True)
L = (d.beta < 1).values; Y = d.yld.values
axf.plot(d.beta, d.tot.abs(), color=INK, lw=0.8, zorder=2); pts(axf, d.beta, d.tot.abs(), d.tot_sem, "o", INK, INK, 2.6, zo=3.5)
for col, se, mk, ls in [("sa", "sa_se", "^", "-"), ("sp", "sp_se", "v", (0, (3, 1.5)))]:
    y = d[col].values; e = d[se].values; xs = d.beta.values
    for i in range(len(xs) - 1):
        c = C_LA if xs[i + 1] < 1 else C_SA
        if xs[i] < 1 < xs[i + 1]:
            t = -np.log(xs[i]) / (np.log(xs[i + 1]) - np.log(xs[i])); ym = np.exp(np.log(y[i]) + t * (np.log(y[i + 1]) - np.log(y[i])))
            axf.plot([xs[i], 1], [y[i], ym], color=C_LA, lw=0.8, ls=ls, zorder=2); axf.plot([1, xs[i + 1]], [ym, y[i + 1]], color=C_SA, lw=0.8, ls=ls, zorder=2)
        else: axf.plot(xs[i:i + 2], y[i:i + 2], color=c, lw=0.8, ls=ls, zorder=2)
    pts(axf, xs[L], y[L], e[L], mk, C_LA, "white", MSZ[mk]); pts(axf, xs[~L & Y], y[~L & Y], e[~L & Y], mk, C_SA, C_SA, MSZ[mk])
    pts(axf, xs[~L & ~Y], y[~L & ~Y], e[~L & ~Y], mk, C_SA, "white", MSZ[mk])
axf.set_yscale("log"); axf.set_ylim(2e-7, 4e-3); logminor(axf, "y")
axf.set_yticks([1e-6, 1e-5, 1e-4, 1e-3]); axf.set_yticklabels([r"$10^{-6}$", r"$10^{-5}$", r"$10^{-4}$", r"$10^{-3}$"])
axf.set_ylabel(r"shear stress ($\alpha=0.5$)", labelpad=1)
hf = [Line2D([], [], marker="o", ms=2.6, mfc=INK, mec=INK, color=INK, lw=0.8),
      (Line2D([], [], marker="^", ms=MSZ["^"], mfc="white", mec=C_LA, mew=0.7, ls=""), Line2D([], [], marker="^", ms=MSZ["^"], mfc=C_SA, mec=C_SA, mew=0.7, ls="")),
      (Line2D([], [], marker="v", ms=MSZ["v"], mfc="white", mec=C_LA, mew=0.7, ls=""), Line2D([], [], marker="v", ms=MSZ["v"], mfc=C_SA, mec=C_SA, mew=0.7, ls=""))]
axf.legend(hf, [r"$|\sigma_{xy}|$", r"$|\sigma_{\mathrm{a}}|$", r"$|\sigma_{\mathrm{p}}|$"], loc="lower left", fontsize=ASs - 0.6, handlelength=1.5, borderaxespad=0.3, **TUP)

for ax in [axc, axd, axe, axf]: ax.tick_params(which="both", labelsize=LSs)
fig.savefig("edfig2_final.pdf"); fig.savefig("edfig2_final.png", dpi=600); fig.savefig("edfig2_final_preview.png", dpi=200)

# ---------------- checks ----------------
y_ = M[M.yld & M.dec_ok]; f_ = M[~M.yld & M.dec_ok]; u_ = M[~M.dec_ok]
for nm, d_ in [("yield", y_), ("flow_resolved", f_), ("decomp_unresolved", u_)]:
    CHK[nm] = dict(n=len(d_), median_abs_dev=float(d_.dev.abs().median()), max_abs_dev=float(d_.dev.abs().max()), median_A_se=float(d_.A_se.median()))
CHK["n_states"] = len(M); CHK["n_no_sigY"] = int((~M.yld).sum()); CHK["unresolved_all_flowing"] = bool((~u_.yld).all())
CHK["corr_A_Avol_resolved"] = float(np.corrcoef(M[M.dec_ok].A, M[M.dec_ok].Avol)[0, 1])
CHK["mean_dev_yield_beta<1"] = float(y_[y_.beta < 1].dev.mean()); CHK["mean_dev_yield_beta>1"] = float(y_[y_.beta > 1].dev.mean())
CHK["max_dev_yield_cell"] = y_.loc[y_.dev.abs().idxmax(), ["alpha", "beta", "A", "Avol", "dev"]].to_dict()
CHK["max_dev_flow_cell"] = f_.loc[f_.dev.abs().idxmax(), ["alpha", "beta", "A", "A_se", "Avol", "dev"]].to_dict()
y2 = y_.copy(); y2["share"] = y2.sa / (y2.sa + y2.sp) / y2.phia
CHK["active_load_share_over_volume_share_yield_median"] = {"beta<1": float(y2[y2.beta < 1].share.median()), "beta>1": float(y2[y2.beta > 1].share.median())}
CHK["unresolved_cells"] = u_[["alpha", "beta"]].to_dict("records")
steps = {}
for a in als:
    d_ = M[M.alpha == a].sort_values("beta").reset_index(drop=True)
    idx = [i for i in range(1, len(d_)) if d_.yld[i - 1] and not d_.yld[i] and d_.beta[i] > 1]
    if idx:
        i = idx[0]; steps[str(a)] = dict(beta_y=float(d_.beta[i - 1]), beta_f=float(d_.beta[i]), dev_y=float(d_.dev[i - 1]), dev_f=float(d_.dev[i]),
                                        ddev=float(d_.dev[i] - d_.dev[i - 1]), dec_ok_f=bool(d_.dec_ok[i]))
CHK["boundary_steps"] = steps
CHK["boundary_max_abs_ddev"] = max((abs(v["ddev"]), k) for k, v in steps.items())
CHK["last_yield_dev_range"] = [min(abs(v["dev_y"]) for v in steps.values()), max(abs(v["dev_y"]) for v in steps.values())]
d5 = M[M.alpha == 0.5].sort_values("beta")
CHK["alpha05"] = dict(no_sigY_from=float(d5[~d5.yld & (d5.beta > 1)].beta.min()), below_floor_tot=d5[d5.tot.abs() < FLOOR].beta.tolist(),
                      below_floor_sa=d5[d5.sa < FLOOR].beta.tolist(), below_floor_sp=d5[d5.sp < FLOOR].beta.tolist(),
                      crossing_sa_sp=float(d5[d5.sp > d5.sa].beta.min()), unresolved=d5[~d5.dec_ok].beta.tolist(),
                      tot_beta2=[float(d5.tot.iloc[-1]), float(d5.tot_sem.iloc[-1])])
CHK["max_sum_rule_violation"] = float(M.sum_err.max())
CHK["n_dev_beyond_colorbar_0.3"] = int((M.dec_ok & (M.dev.abs() > 0.3)).sum())
tex = open(os.environ["MAIN_TEX"]).read() if os.environ.get("MAIN_TEX") and os.path.exists(os.environ["MAIN_TEX"]) else ""
CHK["main_tex_claims"] = {
    "within 0.16 of volume share in yielding states": "within $0.16$" in tex and round(CHK["yield"]["max_abs_dev"], 2) == 0.16,
    "median deviation 0.03": "median deviation $0.03$" in tex and round(CHK["yield"]["median_abs_dev"], 2) == 0.03,
    "large species slightly more than its share": CHK["mean_dev_yield_beta<1"] < 0 < CHK["mean_dev_yield_beta>1"],
    "across boundary deviation changes by at most 0.12": "at most $0.12$" in tex and round(CHK["boundary_max_abs_ddev"][0], 2) == 0.12,
    "alpha=0.5 beta=2 unresolved (Methods)": {"alpha": 0.5, "beta": 2.0} in CHK["unresolved_cells"],
}
json.dump(CHK, open("checks_edfig2_final.json", "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in CHK.items() if k not in ("provenance", "boundary_steps", "unresolved_cells")}, indent=1, default=str))
