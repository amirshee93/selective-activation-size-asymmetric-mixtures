"""Fig. 1 (final).  a: stored pre-shear configuration (tile_a_final.png from tile_a_final.py); b,c: stored configurations of the
corresponding runs (render_tiles.py) + measured flow curves; d: low-shear stress ratio computed from the flow-curve CSVs;
e: PDI of the Methods radius construction.  Run:  python3 tile_a_final.py && python3 fig1_final.py"""
import json, csv, numpy as np, matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe

FSs, LSs, ASs = 11.5, 9.5, 8.4
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False, "xtick.top": True, "ytick.right": True,
    "font.size": LSs, "axes.labelsize": FSs, "xtick.labelsize": LSs, "ytick.labelsize": LSs, "legend.fontsize": LSs,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5, "xtick.direction": "in", "ytick.direction": "in",
    "pdf.fonttype": 42, "savefig.dpi": 600, "image.interpolation": "antialiased",
})
C_LA, C_SA, INK, MUTE = "darkred", "darkblue", "black", "0.40"
R_LA, R_SA, R_PA = "#c0392b", "#2471a3", "#d0d3d4"      # particle colours of the renders
FW, FH = 180.0, 142.0
fig = plt.figure(figsize=(FW / 25.4, FH / 25.4))
def ax_mm(x, y, w, h, **kw): return fig.add_axes([x / FW, y / FH, w / FW, h / FH], **kw)
def T(x, y, s, **kw): return fig.text(x / FW, y / FH, s, **kw)
def letter(x, y, s): T(x, y, rf"$\mathbf{{{s}}}$", fontsize=FSs + 0.5, va="top", ha="left", color=INK)
ov = fig.add_axes([0, 0, 1, 1], facecolor="none", zorder=20); ov.set_axis_off(); ov.set_xlim(0, FW); ov.set_ylim(0, FH)
import os
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA = os.path.join(REPO, "data")
TILES = os.path.join(DATA, "fig1_tiles")
meta = json.load(open(os.path.join(TILES, "tiles_meta.json"))); st = json.load(open(os.path.join(TILES, "tile_a_final_stats.json")))
H_BOX = meta["reference_b0.5"]["L"] / 2

def tile(x, y, w, fn, view):
    ax = ax_mm(x, y, w, w); ax.set_axis_off()
    rr = 0.09 * view
    bg = FancyBboxPatch((-view, -view), 2 * view, 2 * view, boxstyle=f"round,pad=0,rounding_size={rr}", fc="#f2f2f4", ec="none", zorder=0)
    ax.add_patch(bg)
    art = ax.imshow(plt.imread(os.path.join(TILES, fn)), extent=(-view, view, -view, view), interpolation="antialiased")
    clip = FancyBboxPatch((-view, -view), 2 * view, 2 * view, boxstyle=f"round,pad=0,rounding_size={rr}", transform=ax.transData, fc="none", ec="none")
    ax.add_patch(clip); art.set_clip_path(clip)
    ax.add_patch(FancyBboxPatch((-view, -view), 2 * view, 2 * view, boxstyle=f"round,pad=0,rounding_size={rr}", fc="none", ec="#b9b9be", lw=0.5, zorder=10))
    ax.set_xlim(-view, view); ax.set_ylim(-view, view)
    return ax

TOP = 138.5
# ============================ a =============================
letter(1.5, TOP + 2.5, "a")
T(29, TOP + 1.6, r"large active, $\beta=0.5$, pre-shear", ha="center", va="top", fontsize=ASs, color=INK)
tile(4, TOP - 56.5, 50, "tile_a_final.png", H_BOX)
FS = ASs - 0.9
y0 = TOP - 60.3
T(33.0, y0, "backbone", ha="center", va="center", fontsize=FS); T(46.0, y0, "rattler", ha="center", va="center", fontsize=FS)
for k, (lab, cb_, cr_) in enumerate([("large, active", "#c0392b", "#e9b8b1"), ("small, passive", "#80878f", "#d0d3d4")]):
    yy = y0 - 3.45 * (k + 1)
    T(4.5, yy, lab, va="center", fontsize=FS)
    ov.add_patch(Circle((33.0, yy), 1.35 if k == 0 else 0.95, fc=cb_, ec="none")); ov.add_patch(Circle((46.0, yy), 1.35 if k == 0 else 0.95, fc=cr_, ec="none"))
yy = y0 - 3.45 * 3
T(4.5, yy, "bond force", va="center", fontsize=FS)
T(19.5, yy, "weak", va="center", ha="left", fontsize=FS - 0.4, color=MUTE)
grad = mpl.colormaps["Greys"](np.linspace(0.62, 1.0, 64))[None]
gax = ax_mm(26.0, yy - 0.9, 10.0, 1.8); gax.imshow(grad, aspect="auto"); gax.set_axis_off()
T(37.5, yy, "strong", va="center", ha="left", fontsize=FS - 0.4, color=MUTE)
T(29, y0 - 3.45 * 4 - 0.3, "backbone: %d%% large; rattlers: %d%% small" % (round(100 * st["frac_bb_large"]), round(100 * st["frac_ratt_small"])),
  ha="center", va="center", fontsize=ASs - 0.3, color=INK)

# scale bar 2 a0 (a0 = 2R0 = 1; tile spans the box side L)
Lbox = 2 * H_BOX; bar = 2.0 / Lbox * 50.0
ov.plot([6.2, 6.2 + bar], [TOP - 54.0, TOP - 54.0], color="white", lw=2.4, solid_capstyle="butt", zorder=30)
ov.plot([6.2, 6.2 + bar], [TOP - 54.0, TOP - 54.0], color=INK, lw=1.0, solid_capstyle="butt", zorder=31)
ov.text(6.2 + bar / 2, TOP - 52.9, r"$2a_0$", ha="center", va="bottom", fontsize=ASs - 1.2, color=INK, zorder=31, path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])
print("box side L = %.4f a0" % Lbox)
# ============================ b, c =============================
ARROW = 0.75
def arrows(ax, key):
    for X, Y, fx, fy in meta[key]["arrows"]:
        ex, ey = X + ARROW * fx, Y + ARROW * fy
        if np.hypot(fx, fy) * ARROW < 0.12:
            ax.plot(X, Y, "o", ms=0.9, color=INK, zorder=12); continue
        an = ax.annotate("", xy=(ex, ey), xytext=(X, Y), zorder=12, annotation_clip=False,
                         arrowprops=dict(arrowstyle="-|>,head_length=0.2,head_width=0.11", lw=0.45, color=INK, shrinkA=0, shrinkB=0,
                                         path_effects=[pe.withStroke(linewidth=1.1, foreground="white")]))
        an.arrow_patch.set_clip_box(ax.bbox)
D = DATA + "/"
def load_flow(model):
    out = {}
    if model == "reference":
        for beta in (0.5, 2.0):
            rows = list(csv.DictReader(open(os.path.join(DATA, f"Fixed_phi/shear_stress/shear_stress_nr_0.50_beta_{beta:.2f}.csv"))))
            out[beta] = np.array([[float(r["shear_rate"]), float(r["sigma_xy_mean"]), float(r["sigma_xy_sem"])] for r in rows])
    else:
        fn = os.path.join(DATA, "stokes/alpha0.50_phi0.69_%s.csv" % model)
        rows = list(csv.DictReader(open(fn)))
        for beta in (0.5, 2.0):
            out[beta] = np.array([[float(r["shear_rate"]), float(r["sigma"]), float(r["sem"])] for r in rows if abs(float(r["beta"]) - beta) < 1e-6])
    return out
cols = [("reference", 60.5, "b", r"equal force: $f_i=f_0$, $f_L/f_S=1$", ("yield stress", "flows")),
        ("fixed_v0", 121.0, "c", r"Stokes, fixed $v_0$: $f_i=f_0R_i/R_0$, $f_L/f_S=2$", ("flows", "yield stress"))]
S_M = 27.5
for model, x0, L_, sub, outc in cols:
    letter(x0, TOP + 2.5, L_)
    T(x0 + 31.0, TOP + 1.6, sub, ha="center", va="top", fontsize=ASs, color=INK)
    for j, beta in enumerate([0.5, 2.0]):
        xt = x0 + 1.5 + 29.0 * j; yt = TOP - 11.0 - S_M
        ax = tile(xt, yt, S_M, f"tile_{model}_b{beta}.png", H_BOX); arrows(ax, f"{model}_b{beta}")
        T(xt + S_M / 2, yt + S_M + 1.0, ("large active" if beta < 1 else "small active") + rf", $\beta={beta:g}$",
          ha="center", va="bottom", fontsize=ASs, color=C_LA if beta < 1 else C_SA)
    fl = load_flow(model)
    axf = ax_mm(x0 + 13.5, TOP - 59.0, 43, 15.0)
    for beta, cc, mk in [(0.5, C_LA, "o"), (2.0, C_SA, "s")]:
        g, sgm, se = fl[beta].T
        axf.errorbar(g, sgm, yerr=se, fmt=mk + "-", ms=3.2, lw=0.9, color=cc, mfc="none" if beta < 1 else cc, mec=cc, mew=0.7, elinewidth=0.6, capsize=1.0, zorder=3)
        axf.text(6.0e-7, sgm[0], outc[0] if beta < 1 else outc[1], color=cc, fontsize=ASs - 0.4, ha="right", va="center")
    axf.set_xscale("log"); axf.set_yscale("log"); axf.set_ylim(1e-5, 6e-3); axf.set_xlim(2e-9, 2.5e-2)
    axf.set_xticks([1e-6, 1e-4, 1e-2]); axf.set_yticks([1e-5, 1e-4, 1e-3])
    axf.tick_params(labelsize=ASs - 0.6, pad=1.5, which="both", top=True, right=True)
    axf.xaxis.set_minor_locator(mpl.ticker.NullLocator()); axf.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    axf.set_xlabel(r"$\dot\gamma$", fontsize=FSs - 1, labelpad=0); axf.set_ylabel(r"$\langle\sigma_{xy}\rangle$", fontsize=FSs - 1, labelpad=0)
kx, ky = 64.0, TOP - 70.0
for cx, fc, lab in [(kx, R_LA, "active, large"), (kx + 21, R_SA, "active, small"), (kx + 42, R_PA, "passive")]:
    ov.add_patch(Circle((cx, ky), 1.2, fc=fc, ec="#8a8a8a" if fc == R_PA else "none", lw=0.4)); T(cx + 2.0, ky, lab, va="center", fontsize=ASs)
ov.annotate("", xy=(kx + 63.5 + ARROW * S_M / (2 * H_BOX), ky), xytext=(kx + 63.5, ky),
            arrowprops=dict(arrowstyle="-|>,head_length=0.22,head_width=0.12", lw=0.55, color=INK, shrinkA=0, shrinkB=0))
T(kx + 65.6, ky, r"$f_0$; in-plane $f_i\,\hat{\mathbf{n}}_i$", va="center", fontsize=ASs)

# ============================ d =============================
RB, RH = 9.5, 40.0
letter(1.5, RB + RH + 11.0, "d")
def ratio(a, b):   # |sigma|(beta=.5)/|sigma|(beta=2) at gamma_dot = 1e-6 with propagated s.e.
    r = abs(a[1]) / abs(b[1]); e = r * np.hypot(a[2] / abs(a[1]), b[2] / abs(b[1])); return r, e
fr = load_flow("reference"); fv = load_flow("fixed_v0")
rows = list(csv.DictReader(open(os.path.join(DATA, "stokes/alpha0.50_phi0.69_species_pe.csv")))); print("species_pe header:", list(rows[0].keys()))
def pick(b):
    k = list(rows[0].keys()); rr = [r for r in rows if abs(float(r["beta"]) - b) < 1e-6 and abs(float(r["shear_rate"]) - 1e-6) < 1e-12][0]
    return [1e-6, float(rr["sigma"]), float(rr["sem"])]
r_ref = ratio(fr[0.5][0], fr[2.0][0]); r_v0 = ratio(fv[0.5][0], fv[2.0][0]); r_pe = ratio(pick(0.5), pick(2.0))
print("ratios  ref %.3g+-%.2g   fixed v0 %.3g+-%.2g   fixed Pe_i %.3g+-%.2g" % (*r_ref, *r_v0, *r_pe))
axd = ax_mm(15, RB, 66, RH)
axd.set_xscale("log", base=2); axd.set_yscale("log")
axd.axvspan(1, 2, color="#f7e7e4", lw=0, zorder=0)
axd.axhline(1, color="#8e8e93", lw=0.5, ls=(0, (3, 2)), zorder=1)
pts = [(0.5, 86, None, "s", r"fixed $\mathrm{Pe}_i$", +1), (1.0, 18, None, "o", "equal force", +1), (2.0, 0.11, 0.03, "D", r"fixed $v_0$", -1)]
for x, y, e, mk, lab, sgn in pts:
    axd.errorbar(x, y, yerr=e, fmt=mk, ms=5.2, mfc=INK, mec=INK, mew=0.6, ecolor=INK, elinewidth=0.8, capsize=2.0, zorder=4)
    f0_, f1_ = (1.5, 4.2) if sgn > 0 else (1 / 1.55, 1 / 3.2)
    axd.annotate("", xy=(x, y * f1_), xytext=(x, y * f0_), arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", lw=0.8, color=INK, shrinkA=0, shrinkB=0), zorder=3)
axd.text(0.56, 86, r"fixed $\mathrm{Pe}_i$", fontsize=ASs, va="center", ha="left")
axd.text(1.09, 18, "equal force", fontsize=ASs, va="center", ha="left")
axd.text(1.85, 0.11, r"fixed $v_0$", fontsize=ASs, va="center", ha="right")
axd.set_xlim(0.36, 4.7); axd.set_ylim(0.02, 500)
axd.set_xticks([0.5, 1, 2]); axd.set_xticklabels([r"$1/2$", r"$1$", r"$2$"]); axd.xaxis.set_minor_locator(mpl.ticker.NullLocator())
axd.set_yticks([0.1, 1, 10, 100]); axd.set_yticklabels([r"$10^{-1}$", r"$10^{0}$", r"$10^{1}$", r"$10^{2}$"])
axd.yaxis.set_minor_locator(mpl.ticker.LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=20)); axd.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
axd.set_xlabel(r"$f_L/f_S$", labelpad=1)
axd.set_ylabel(r"$\langle\sigma_{xy}\rangle_{\beta=0.5}/\langle\sigma_{xy}\rangle_{\beta=2}$", labelpad=1)
axd.text(0.38, 1.3, "small-active member flows", fontsize=ASs, color=C_SA, va="bottom", ha="left")
axd.text(0.38, 0.77, "large-active member flows", fontsize=ASs, color=C_LA, va="top", ha="left")
axd.text(1.41, 380, "threshold\nbracket", ha="center", va="top", fontsize=ASs, color=C_LA, linespacing=1.0)
axd.text(4.6, 380, r"$\dot\gamma=10^{-6}$", ha="right", va="top", fontsize=ASs, color=MUTE)
axd.plot([2.5], [0.02], marker="^", ms=5.0, mfc=C_LA, mec="white", mew=0.5, clip_on=False, zorder=6)
axd.text(2.66, 0.032, "load-ratio\nestimate", fontsize=ASs, color=C_LA, ha="left", va="bottom", linespacing=1.0)

# ============================ e =============================
letter(101, RB + RH + 11.0, "e")
def radii(alpha, beta, R0=0.5):
    RA = R0 / (alpha + (1 - alpha) * beta ** 3) ** (1 / 3); RC = beta * RA
    return np.array([RA, RA * 2 ** .5, RC, RC * 2 ** .5])
def pdi(alpha, beta):
    x = np.array([alpha / 2, alpha / 2, (1 - alpha) / 2, (1 - alpha) / 2]); R = radii(alpha, beta)
    return (x * R ** 2).sum() / (x * R).sum() ** 2
print("PDI I, II, III = %.4f %.4f %.4f   (Table 1: 1.1438 1.1060 1.0551)" % (pdi(.5, .5), pdi(.1, .5), pdi(.1, 2.0)))
axe = ax_mm(113, RB, 44, RH)
al = np.linspace(0.005, 0.995, 199); be = np.exp(np.linspace(np.log(0.5), np.log(2), 201))
P = np.array([[pdi(a, b) for a in al] for b in be])
cm_ = LinearSegmentedColormap.from_list("g", mpl.colormaps["Greys"](np.linspace(0.04, 0.72, 256)))
im = axe.pcolormesh(al, be, P, cmap=cm_, shading="gouraud", vmin=1.03, vmax=1.16, rasterized=True)
axe.set_yscale("log"); axe.set_yticks([0.5, 1, 2]); axe.set_yticklabels([r"$0.5$", r"$1.0$", r"$2.0$"]); axe.yaxis.set_minor_locator(mpl.ticker.NullLocator())
axe.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9]); axe.set_xticklabels([r"$0.1$", r"$0.3$", r"$0.5$", r"$0.7$", r"$0.9$"])
axe.tick_params(axis="x", pad=3.6)
axe.set_xlabel(r"$\alpha=N_a/N$", labelpad=1); axe.set_ylabel(r"$\beta=R_p/R_a$", labelpad=1)
pairs = [("I", (0.5, 0.5), (0.5, 2.0), "o"), ("II", (0.1, 0.5), (0.9, 2.0), "s"), ("III", (0.1, 2.0), (0.9, 0.5), "^")]
for name, A, B, mk in pairs:
    axe.plot([A[0], B[0]], [A[1], B[1]], color="white", lw=1.6, solid_capstyle="round", zorder=2, alpha=0.9)
    axe.plot([A[0], B[0]], [A[1], B[1]], color=INK, lw=0.55, ls=(0, (2.2, 1.4)), zorder=3)
    for (a, b) in (A, B):
        axe.plot(a, b, mk, ms=6.2, mfc=C_LA if b < 1 else C_SA, mec="white", mew=0.9, zorder=5, clip_on=False)
axe.plot(0.5, 1.0, "o", ms=3.2, mfc="white", mec=INK, mew=0.7, zorder=6)
axe.set_xlim(0, 1); axe.set_ylim(0.5, 2.0)
cax = ax_mm(159.5, RB, 2.0, RH)
cb = fig.colorbar(im, cax=cax); cb.outline.set_linewidth(0.4); cb.set_ticks([1.04, 1.08, 1.12])
cb.ax.tick_params(labelsize=ASs, width=0.4, length=2, direction="in"); cb.set_label(r"$\mathrm{PDI}$", labelpad=2, fontsize=FSs - 1)
cb.ax.set_yticklabels([r"$1.04$", r"$1.08$", r"$1.12$"])
# keys above e
yk1, yk2 = RB + RH + 3.3, RB + RH + 7.3
for i, (nm, _, _, mk) in enumerate(pairs):
    ov.plot([113.8 + 16.5 * i], [yk1], marker=mk, ms=4.2, mfc="#9a9a9a", mec="white", mew=0.5, ls="")
    T(115.6 + 16.5 * i, yk1, rf"System $\mathrm{{{nm}}}$", va="center", fontsize=ASs)
for cx, cc_, lab in [(113.8, C_LA, "large class active"), (141.0, C_SA, "small class active")]:
    ov.plot([cx], [yk2], marker="o", ms=4.2, mfc=cc_, mec="white", mew=0.5, ls="")
    T(cx + 1.8, yk2, lab, va="center", fontsize=ASs)
fig.savefig("fig1_final.pdf"); fig.savefig("fig1_final.png", dpi=600); fig.savefig("fig1_final_preview.png", dpi=200)
