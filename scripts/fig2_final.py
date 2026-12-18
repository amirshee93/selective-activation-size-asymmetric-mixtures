"""Fig. 2 (final).  Real data only.  Run: python3 fig2_final.py   (writes fig2_final.{png,pdf}, fig2_final_preview.png, checks_fig2_final.json)
Sources (ROOT = data/, gen_r4 = scripts/common/gen_r4.py):
 a  ROOT/Fixed_phi/shear_stress_pdfs/phi_nr_{a}_size_{b}_sr_1.0e-06.csv   PDFs of |sigma_xy| pooled over realizations
 b  ROOT/Fixed_phi/shear_stress/shear_stress_nr_{a}_beta_{b}.csv          mean +- s.e.m. over 5 realizations; HB fit accepted if rel. error < 25 %
 c  same grid: apparent yield stress; dashed contour S_sigma = 0.5 from the skewness of the PDFs (gen_r4.collect_skew)
 d  ROOT/Fixed_Pe/shear_stress/{passive,active_passive,active}/data/shear_stress_phi_0.69_beta_{0.50,2.00}.csv
 e  w = (sigma_member - sigma_all-active)/(sigma_all-passive - sigma_all-active), gdot = 1e-6; large-active member uses the beta=0.5 files, small-active the beta=2.0 files
 f  backbone membership of the stored pre-shear snapshots reference_beta{0.5,2.0}_idx0_equilibrium.npz (same rule as Fig. 1a)
"""
import sys, os, json, numpy as np, matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "common"))
import gen_r4 as G
ROOT = G.ROOT
SNAP = os.path.join(ROOT, "stokes", "snapshots") + "/"
CHK = {}

# ---------------- style: identical to fig1_final.py ----------------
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
C_LA, C_SA, INK, MUTE, C_PAS, C_PASBAR = "darkred", "darkblue", "black", "0.40", "0.55", "#c7c7cc"
FW, FH = 180.0, 112.0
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

SYSM = {"I": "o", "II": "s", "III": "^"}
STATES = [("I", 0.5, 0.5), ("I", 0.5, 2.0), ("II", 0.1, 0.5), ("II", 0.9, 2.0), ("III", 0.1, 2.0), ("III", 0.9, 0.5)]
rows = G.collect_fixed_phi()

# ---------------- geometry (mm) ----------------
R1, R2, H = 62.0, 10.0, 41.0
XA, XB, XC, WA = 14.0, 71.0, 128.0, 40.0
axa = ax_mm(XA, R1, WA, H); axb = ax_mm(XB, R1, WA, H); axc = ax_mm(XC, R1, 31.0, H); cax = ax_mm(XC + 33.0, R1, 2.0, H)
axd = ax_mm(XA, R2, WA, H); axe = ax_mm(83.0, R2, 30.0, H); axf = ax_mm(XC, R2, 40.0, H)
TOPL, BOTL = R1 + H + 7.5, R2 + H + 7.5
for x, y, s in [(1.5, TOPL, "a"), (58.0, TOPL, "b"), (115.0, TOPL, "c"), (1.5, BOTL, "d"), (58.0, BOTL, "e"), (115.0, BOTL, "f")]:
    letter(x, y, s)

# ---------------- a: PDFs ----------------
for sysn, a, b in STATES:
    x, y = G.load_pdf(os.path.join(ROOT, "Fixed_phi", "shear_stress_pdfs", "phi_nr_%.2f_size_%s_sr_1.0e-06.csv" % (a, format(b, "0>4.2f"))))
    c = C_LA if b < 1 else C_SA; main = sysn == "I"
    axa.plot(x, y, color=c, lw=1.1 if main else 0.6, alpha=1 if main else 0.6, zorder=3 if main else 2, ls="-" if main else (0, (3, 1.5)))
    xm = np.geomspace(1.6e-5, 2.4e-3, 9 if main else 7) * (1.0 if main else 1.08)
    ym = np.interp(np.log(xm), np.log(x), y, left=np.nan, right=np.nan)
    ok = np.isfinite(ym) & (ym > 90)
    axa.plot(xm[ok], ym[ok], SYSM[sysn], ms=4.4 if main else 3.4, mfc=c if b > 1 else "none", mec=c, mew=0.7,
             alpha=1 if main else 0.7, zorder=4 if main else 2, ls="")
axa.set_xscale("log"); axa.set_yscale("log"); axa.set_xlim(1e-5, 3e-3); axa.set_ylim(80, 3e4); logminor(axa)
pow10(axa, "x", [-5, -4, -3]); pow10(axa, "y", [2, 3, 4])
axa.set_xlabel(r"$|\sigma_{xy}|$", labelpad=1); axa.set_ylabel(r"$\mathrm{PDF}$", labelpad=1)
axa.text(1.2e-5, 2.2e4, "small active", color=C_SA, fontsize=ASs, va="top")
axa.text(2.7e-3, 2.2e4, "large active", color=C_LA, fontsize=ASs, va="top", ha="right")
axa.text(2.6e-3, 1.05e4, r"$\dot\gamma=10^{-6}$", color=MUTE, fontsize=ASs, va="top", ha="right")

# ---------------- b: flow curves ----------------
gg = np.geomspace(5e-7, 1.5e-2, 100)
for sysn, a, b in STATES:
    d = np.genfromtxt(os.path.join(ROOT, "Fixed_phi", "shear_stress", "shear_stress_nr_%.2f_beta_%.2f.csv" % (a, b)), delimiter=",", names=True)
    g, s, se = d["shear_rate"], d["sigma_xy_mean"], d["sigma_xy_sem"]
    c = C_LA if b < 1 else C_SA; main = sysn == "I"
    sy, k, n, rel, ok = G.fit_hb(g, s)
    CHK["HB_%s_%s" % (a, b)] = dict(sigmaY=float(sy), rel=float(rel), accepted=bool(ok and rel < 0.25))
    if ok and rel < 0.25:
        axb.plot(gg, G.hb(gg, sy, k, n), color=c, lw=0.9 if main else 0.6, alpha=0.9 if main else 0.6, zorder=2, ls="-" if main else (0, (3, 1.5)))
    axb.errorbar(g, s, yerr=se, fmt=SYSM[sysn], ms=4.4 if main else 3.4, mfc=c if b > 1 else "none", mec=c, mew=0.7,
                 ecolor=c, elinewidth=0.6, capsize=1.5, capthick=0.6, alpha=1 if main else 0.65, zorder=4 if main else 3)
    CHK["flow_%s_%s_1e-6" % (a, b)] = [float(s[0]), float(se[0])]
axb.set_xscale("log"); axb.set_yscale("log"); axb.set_xlim(5e-7, 2e-2); axb.set_ylim(2e-6, 5e-2); logminor(axb)
pow10(axb, "x", [-6, -4, -2]); pow10(axb, "y", [-5, -4, -3, -2])
axb.set_xlabel(r"$\dot\gamma$", labelpad=1); axb.set_ylabel(r"$\langle\sigma_{xy}\rangle$", labelpad=1)
floor_line(axb, 5e-7, 2e-2)
axb.text(1.7e-2, FLOOR * 1.12, "floor", fontsize=ASs - 0.9, color="0.45", ha="right", va="bottom")
fI, fII = CHK["flow_0.5_0.5_1e-6"], CHK["flow_0.5_2.0_1e-6"]
r1 = fI[0] / fII[0]; CHK["ratio_I"] = r1
axb.annotate("", xy=(1e-6, fII[0] * 1.35), xytext=(1e-6, fI[0] * 0.72), arrowprops=dict(arrowstyle="<->", lw=0.6, color=MUTE, shrinkA=0, shrinkB=0, mutation_scale=5))
axb.text(1.5e-6, 9e-5, r"$\times%.0f$" % r1, fontsize=ASs, color=MUTE, va="center")
axb.text(6.5e-7, 1.4e-3, "large active", color=C_LA, fontsize=ASs, va="bottom")
axb.text(3.0e-4, 1.1e-5, "small active", color=C_SA, fontsize=ASs, va="center")
axb.text(0.04, 0.92, "System", transform=axb.transAxes, fontsize=ASs, va="center", ha="left", color=MUTE)
for i, k in enumerate(SYSM):
    axb.plot([0.47 + 0.19 * i], [0.92], SYSM[k], ms=4.0, mfc="0.65", mec="0.35", mew=0.6, ls="", transform=axb.transAxes, clip_on=False)
    axb.text(0.47 + 0.19 * i + 0.045, 0.92, r"$\mathrm{%s}$" % k, transform=axb.transAxes, fontsize=ASs, va="center", ha="left")

# ---------------- c: sigma_Y map ----------------
als, bs, Y = G.grid(rows, "sigma_Y_raw")
msk = (als >= 0.1 - 1e-9) & (als <= 0.9 + 1e-9); als, Y = als[msk], Y[:, msk]
Ym = np.ma.masked_where(~np.isfinite(Y) | (Y <= 0), Y)
cm = LinearSegmentedColormap.from_list("mg", mpl.colormaps["magma_r"](np.linspace(0.08, 0.92, 256))); cm.set_bad("white")
valid = Y[np.isfinite(Y) & (Y > 0)]
im = axc.pcolormesh(G.edges_lin(als), G.edges_log(bs), Ym, cmap=cm, norm=LogNorm(vmin=valid.min(), vmax=valid.max()),
                    shading="flat", rasterized=True, edgecolors="none")
skew = G.collect_skew(); Sk = np.full_like(Y, np.nan)
for j, b in enumerate(bs):
    for i, a in enumerate(als):
        Sk[j, i] = skew.get((float(np.round(a, 2)), float(np.round(b, 2))), skew.get((a, b), np.nan))
AA, BB = np.meshgrid(als, bs)
axc.contour(AA, BB, Sk, levels=[0.5], colors=INK, linestyles=[(0, (3, 1.8))], linewidths=0.8)
axc.set_yscale("log"); axc.set_yticks([0.5, 1, 2]); axc.set_yticklabels([r"$0.5$", r"$1.0$", r"$2.0$"]); axc.yaxis.set_minor_locator(mpl.ticker.NullLocator())
axc.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9]); axc.set_xticklabels([num(v, 1) for v in (0.1, 0.3, 0.5, 0.7, 0.9)])
axc.set_xlim(G.edges_lin(als)[0], G.edges_lin(als)[-1]); axc.set_ylim(G.edges_log(bs)[0], G.edges_log(bs)[-1])
axc.set_xlabel(r"$\alpha=N_a/N$", labelpad=1); axc.set_ylabel(r"$\beta=R_p/R_a$", labelpad=1)
for sysn, a, b in STATES:
    axc.plot(a, b, SYSM[sysn], ms=4.6, mfc=C_LA if b < 1 else C_SA, mec="white", mew=0.7, zorder=5, clip_on=False)
axc.text(0.72, 1.88, r"no $\sigma_Y$", fontsize=ASs, ha="center", va="center", color=INK)
cb = fig.colorbar(im, cax=cax); cb.outline.set_linewidth(0.4)
cb.set_ticks([2e-4, 4e-4, 6e-4, 1e-3]); cb.ax.set_yticklabels([r"$2$", r"$4$", r"$6$", r"$10$"]); cb.ax.minorticks_off()
cb.ax.tick_params(labelsize=ASs, width=0.4, length=2, direction="in")
T(XC + 33.0 + 3.6, R1 + H + 1.3, r"$\sigma_Y\ (10^{-4})$", fontsize=ASs + 0.6, ha="center", va="bottom")
CHK["n_resolved"] = int(np.isfinite(Y).sum()); CHK["n_cells"] = int(Y.size); CHK["sigmaY_range"] = [float(valid.min()), float(valid.max())]

# ---------------- d: passivation flow curves ----------------
FP = os.path.join(ROOT, "Fixed_Pe", "shear_stress")
def fl(sub, b):
    d = np.genfromtxt(os.path.join(FP, sub, "data", "shear_stress_phi_0.69_beta_%.2f.csv" % b), delimiter=",", names=True)
    g = d["shear_rate"] if "shear_rate" in d.dtype.names else d["gamma_dot"]
    s = d["sigma_xy_mean"] if "sigma_xy_mean" in d.dtype.names else d["shear_stress"]
    se = d["sigma_xy_sem"] if "sigma_xy_sem" in d.dtype.names else None
    return g, s, se
curves = [("passive", 0.5, C_PAS, "s", "none", "all passive"), ("active_passive", 0.5, C_LA, "o", "none", "large active"),
          ("active_passive", 2.0, C_SA, "o", C_SA, "small active"), ("active", 0.5, INK, "D", "none", "all active")]
for sub, b, c, mk, mfc, lab in curves:
    g, s, se = fl(sub, b)
    axd.plot(g, s, color=c, lw=0.9, zorder=2, ls="-" if sub == "active_passive" else (0, (3, 1.5)))
    axd.errorbar(g, s, yerr=se, fmt=mk, ms=4.4 if mk != "D" else 3.8, mfc=mfc, mec=c, mew=0.7, ecolor=c, elinewidth=0.6, capsize=1.5, capthick=0.6, zorder=3, label=lab)
    CHK["pass_%s_%s" % (sub, b)] = float(s[0])
axd.set_xscale("log"); axd.set_yscale("log"); axd.set_xlim(5e-7, 2e-2); axd.set_ylim(2e-6, 5e-2); logminor(axd)
pow10(axd, "x", [-6, -4, -2]); pow10(axd, "y", [-5, -4, -3, -2])
axd.set_xlabel(r"$\dot\gamma$", labelpad=1); axd.set_ylabel(r"$\langle\sigma_{xy}\rangle$", labelpad=1)
floor_line(axd, 5e-7, 2e-2)
axd.text(1.7e-2, FLOOR * 1.12, "floor", fontsize=ASs - 0.9, color="0.45", ha="right", va="bottom")
hd, ld = axd.get_legend_handles_labels()
axd.legend([h[0] if isinstance(h, tuple) else h for h in hd], ld, loc="upper left", ncol=2, bbox_to_anchor=(0.0, 1.0), fontsize=ASs - 0.4, handlelength=1.1, handletextpad=0.1, labelspacing=0.2, columnspacing=0.5, borderaxespad=0.25)

# ---------------- e: recovered rigidity ----------------
sa, sp_ = CHK["pass_active_0.5"], CHK["pass_passive_0.5"]
sa2, sp2 = fl("active", 2.0)[1][0], fl("passive", 2.0)[1][0]
gL, sL, seL = fl("active_passive", 0.5); gS, sS, seS = fl("active_passive", 2.0)
wL = (sL[0] - sa) / (sp_ - sa); wS = (sS[0] - sa2) / (sp2 - sa2)
eL = seL[0] / (sp_ - sa); eS = seS[0] / (sp2 - sa2)
CHK.update(w_large_active=float(wL), w_small_active=float(wS), w_err_large=float(eL), w_err_small=float(eS),
           ref_beta2=[float(sa2), float(sp2)], ref_beta05=[float(sa), float(sp_)])
ys = [1, 0]
axe.barh(ys, [wL, wS], height=0.52, color=[C_LA, C_SA], zorder=2, lw=0)
axe.errorbar([wL, wS], ys, xerr=[eL, eS], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.8, capthick=0.6, zorder=3)
for y, w, lab in [(1, wL, "large active\n(rattlers\npassivated)"), (0, wS, "small active\n(backbone\npassivated)")]:
    axe.text(-0.06, y, lab, ha="right", va="center", fontsize=ASs, linespacing=1.0, color=C_LA if y == 1 else C_SA)
axe.text(wL + eL + 0.04, 1, num(wL, 2), ha="left", va="center", fontsize=ASs + 0.6)
axe.text(wS + eS + 0.04, 0, num(wS, 2), ha="left", va="center", fontsize=ASs + 0.6)
axe.set_xlim(0, 1.0); axe.set_ylim(-0.75, 1.75); axe.set_yticks([]); axe.tick_params(axis="y", which="both", left=False, right=False)
axe.set_xticks([0, 0.5, 1]); axe.set_xticklabels([r"$0$", r"$0.5$", r"$1$"])
axe.set_xlabel(r"$w$", labelpad=1)
axe.text(0.03, -0.70, "all active", fontsize=ASs - 0.9, color=MUTE, ha="left", va="bottom")
axe.text(0.97, -0.70, "all passive", fontsize=ASs - 0.9, color=MUTE, ha="right", va="bottom")

# ---------------- f: backbone membership (stored pre-shear snapshots) ----------------
def radii(alpha, beta, R0=0.5):
    RA = R0 / (alpha + (1 - alpha) * beta ** 3) ** (1 / 3); RC = beta * RA
    return np.array([RA, RA * 2 ** .5, RC, RC * 2 ** .5])
def membership(beta):
    d = np.load(SNAP + "reference_beta%s_idx0_equilibrium.npz" % beta)
    L = float(d["box"][0]); p = d["position"].astype(float); t = d["typeid"]; R = radii(0.5, beta)[t]; N = len(R)
    tr = cKDTree((p + L / 2) % L, boxsize=L); pr = tr.query_pairs(2 * R.max(), output_type="ndarray")
    dv = p[pr[:, 1]] - p[pr[:, 0]]; dv -= L * np.round(dv / L)
    k = np.linalg.norm(dv, axis=1) < R[pr[:, 0]] + R[pr[:, 1]]; pr = pr[k]
    alive = np.ones(N, bool)
    while True:
        m = alive[pr[:, 0]] & alive[pr[:, 1]]; z = np.bincount(pr[m].ravel(), minlength=N); rm = alive & (z < 4)
        if not rm.any(): break
        alive[rm] = False
    act = t < 2
    return float(alive[act].mean()), float(alive[~act].mean()), int(act.sum()), int((~act).sum()), float((4 / 3 * np.pi * R ** 3).sum() / L ** 3)
memb = {b: membership(b) for b in (0.5, 2.0)}; CHK["membership"] = {str(k): v for k, v in memb.items()}
xs = np.array([0, 1]); wbar = 0.34
axf.bar(xs - wbar / 2, [100 * memb[0.5][0], 100 * memb[2.0][0]], width=wbar, color=[C_LA, C_SA], zorder=2, lw=0)
axf.bar(xs + wbar / 2, [100 * memb[0.5][1], 100 * memb[2.0][1]], width=wbar, color=C_PASBAR, zorder=2, lw=0)
for x0, (fa, fp, na, npp, phi) in zip(xs, [memb[0.5], memb[2.0]]):
    axf.text(x0 - wbar / 2, 100 * fa + 1.5, r"$%.0f\%%$" % (100 * fa), ha="center", va="bottom", fontsize=ASs)
    axf.text(x0 + wbar / 2, 100 * fp + 1.5, r"$%.0f\%%$" % (100 * fp), ha="center", va="bottom", fontsize=ASs)
axf.set_xticks(xs); axf.set_xticklabels(["large active\n" + r"$\beta=0.5$", "small active\n" + r"$\beta=2.0$"], fontsize=ASs, linespacing=1.15)
for t_, c in zip(axf.get_xticklabels(), [C_LA, C_SA]): t_.set_color(c)
axf.set_ylim(0, 100); axf.set_yticks([0, 25, 50, 75, 100]); axf.set_yticklabels([r"$0$", r"$25$", r"$50$", r"$75$", r"$100$"])
axf.set_ylabel(r"backbone fraction $(\%)$", labelpad=1); axf.set_xlim(-0.6, 1.6)
axf.tick_params(axis="x", which="both", bottom=False, top=False, pad=2.5)
pa = (mpl.patches.Patch(color=C_LA), mpl.patches.Patch(color=C_SA)); pp = mpl.patches.Patch(color=C_PASBAR)
axf.legend([pa, pp], ["active", "passive"], handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, loc="upper right",
           handlelength=1.4, handletextpad=0.4, fontsize=ASs, bbox_to_anchor=(1.0, 1.03))

fig.savefig("fig2_final.pdf"); fig.savefig("fig2_final.png", dpi=600); fig.savefig("fig2_final_preview.png", dpi=200)
json.dump(CHK, open("checks_fig2_final.json", "w"), indent=1)
print(json.dumps({k: v for k, v in CHK.items() if not k.startswith(("flow_", "HB_"))}, indent=1, default=str))
