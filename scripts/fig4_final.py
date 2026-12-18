"""Fig. 4 (final).  Real data only.  Run: python3 theta.py && python3 fig4_final.py
(writes fig4_final.{png,pdf}, fig4_final_preview.png, checks_fig4_final.json)
Sources:
 a,b,c  reference: data/Fixed_phi/shear_stress/shear_stress_nr_0.50_beta_{0.50,2.00}.csv   (mean +- s.e.m., five realizations)
        Stokes:    data/stokes/alpha0.50_phi0.69_{fixed_v0,species_pe}.csv    (mean +- s.e.m., five realizations; fixed Pe_i: N = 8000)
 c      propulsion force per active subtype f_i/f0 = 1 (reference), R_i/R0 (fixed v0), R0/R_i (fixed Pe_i) = Table 2; outcome = low-shear stress vs 5e-5 floor
 d,e,f  stored pre-shear configurations (end of the 1e5-step equilibration, realization idx0) analysed by theta.py -> theta_snapshots.json
"""
import sys, os, json, csv, numpy as np, matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "common"))
import gen_r4 as G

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
C_LA, C_SA, INK, MUTE = "darkred", "darkblue", "black", "0.40"
HALO = "0.80"
FLOOR = 5e-5
FW, FH = 180.0, 122.0
fig = plt.figure(figsize=(FW / 25.4, FH / 25.4))
def ax_mm(x, y, w, h, **kw): return fig.add_axes([x / FW, y / FH, w / FW, h / FH], **kw)
def T(x, y, s, **kw): return fig.text(x / FW, y / FH, s, **kw)
def letter(x, y, s): T(x, y, r"$\mathbf{%s}$" % s, fontsize=FSs + 0.5, va="top", ha="left", color=INK)
ov = fig.add_axes([0, 0, 1, 1], facecolor="none", zorder=20); ov.set_axis_off(); ov.set_xlim(0, FW); ov.set_ylim(0, FH)
def logminor(ax, which="both"):
    for a in ([ax.xaxis, ax.yaxis] if which == "both" else [getattr(ax, which + "axis")]):
        a.set_minor_locator(mpl.ticker.LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=20))
        a.set_minor_formatter(mpl.ticker.NullFormatter())
def pow10(ax, which, exps):
    getattr(ax, "set_%sticks" % which)([10.0 ** e for e in exps])
    getattr(ax, "set_%sticklabels" % which)([r"$10^{%d}$" % e for e in exps])
CHK = {"provenance": __doc__}

# ------------------------------------------------------------------ data
S = os.path.join(G.ROOT, "stokes") + "/"
def radii(beta, alpha=0.5, R0=0.5):
    RA = R0 / (alpha + (1 - alpha) * beta ** 3) ** (1 / 3); return np.array([RA, RA * 2 ** .5])   # the two active subtypes
def fsub(conv, beta):
    R = radii(beta); return {"ref": np.ones(2), "v0": R / 0.5, "pe": 0.5 / R}[conv]
def load_ref(b):
    f = os.path.join(G.ROOT, "Fixed_phi", "shear_stress", "shear_stress_nr_0.50_beta_%.2f.csv" % b)
    r = list(csv.DictReader(open(f))); g = np.array([float(x["shear_rate"]) for x in r])
    s = np.array([float(x["sigma_xy_mean"]) for x in r]); e = np.array([float(x["sigma_xy_sem"]) for x in r])
    o = np.argsort(g); return g[o], s[o], e[o], f
def load_stokes(name, b):
    f = S + name; r = [x for x in csv.DictReader(open(f)) if abs(float(x["beta"]) - b) < 1e-6]
    g = np.array([float(x["shear_rate"]) for x in r]); s = np.array([float(x["sigma"]) for x in r])
    e = np.array([float(x["sem"]) for x in r]); o = np.argsort(g); return g[o], s[o], e[o], f
# key, label, marker, linestyle, snapshot model, f_L/f_S
CONV = [("ref", "equal force", "o", "-", "reference", "1"),
        ("v0", r"Stokes, fixed $v_0$", "D", ":", "fixed_v0", "2"),
        ("pe", r"Stokes, fixed $\mathrm{Pe}_i$", "s", "--", "fixed_pe", "1/2")]
MEM = [(0.5, C_LA, "large active"), (2.0, C_SA, "small active")]
MS = {"o": 4.6, "D": 4.0, "s": 4.1}
FLOW = {}
for key, *_ in CONV:
    for b, *_ in MEM:
        g, s, e, f = (load_ref(b) if key == "ref" else load_stokes("alpha0.50_phi0.69_fixed_v0.csv" if key == "v0" else "alpha0.50_phi0.69_species_pe.csv", b))
        sy, k, n, rel, ok = G.fit_hb(g, s)
        FLOW[(key, b)] = dict(g=g, s=s, e=e, flows=bool(s[0] <= FLOOR))
        CHK["flow_%s_b%g" % (key, b)] = dict(file=f, gdot=g.tolist(), sigma=s.tolist(), sem=e.tolist(), sigma_1e6=float(s[0]), flows=bool(s[0] <= FLOOR),
                                           HB_sigmaY=sy, HB_rel_err=rel, f_subtypes=fsub(key, b).round(3).tolist())
def fl(key, b): return FLOW[(key, b)]["flows"]
def mface(c, b): return "white" if b < 1 else c      # unified with Figs. 1-3: large active open (red), small active filled (blue)
def halo(ax, x, y, ms):
    ax.plot([x], [y], "o", ms=ms * 2.35, mfc=HALO, mec="none", zorder=1.5, clip_on=False)
EB = dict(elinewidth=0.6, capsize=1.0, capthick=0.6)

# ------------------------------------------------------------------ layout (mm)
X0 = [14.5, 74.5, 134.5]; AW = 43.5; H = 38.0
R1 = 69.5; R2 = 13.5
axa, axb, axc = [ax_mm(x, R1, AW, H) for x in X0]
axd, axe, axf = [ax_mm(x, R2, AW, H) for x in X0]
for ax, L_ in zip([axa, axb, axc, axd, axe, axf], "abcdef"):
    pos = ax.get_position()
    letter(pos.x0 * FW - 13.0, pos.y1 * FH + 5.0, L_)

# ---------------- a: flow curves
XL = (3e-7, 1.6e-2)
for key, lab, mk, ls, _, _ in CONV:
    for b, c, _ in MEM:
        d = FLOW[(key, b)]
        axa.errorbar(d["g"], d["s"], yerr=d["e"], fmt=mk, ls=ls, ms=MS[mk], color=c, lw=0.9, mfc=mface(c, b), mec=c, mew=0.7, ecolor=c, zorder=3, **EB)
axa.plot(XL, [FLOOR] * 2, color="0.55", lw=0.5, ls=(0, (3, 2)), zorder=1)
axa.text(1.2e-2, FLOOR * 0.88, "floor", fontsize=ASs, color=MUTE, ha="right", va="top")
axa.set_xscale("log"); axa.set_yscale("log"); axa.set_xlim(*XL); axa.set_ylim(2e-6, 8e-3)
pow10(axa, "x", [-6, -4, -2]); pow10(axa, "y", [-5, -4, -3]); logminor(axa)
axa.set_xlabel(r"$\dot\gamma$", labelpad=0); axa.set_ylabel(r"$\langle\sigma_{xy}\rangle$", labelpad=1)
axa.text(0.05, 0.95, "large active", color=C_LA, fontsize=ASs, transform=axa.transAxes, va="top")
axa.text(0.05, 0.855, "small active", color=C_SA, fontsize=ASs, transform=axa.transAxes, va="top")

# ---------------- b: stress ratio
axb.plot(XL, [1, 1], color="0.55", lw=0.5, zorder=1)
RAT = {}
for key, lab, mk, ls, _, fr in CONV:
    A, B = FLOW[(key, 0.5)], FLOW[(key, 2.0)]
    r_ = A["s"] / B["s"]; er = r_ * np.hypot(A["e"] / A["s"], B["e"] / B["s"]); RAT[key] = (r_, er)
    CHK["ratio_" + key] = dict(ratio=r_.round(4).tolist(), err=er.round(4).tolist())
    axb.errorbar(A["g"], r_, yerr=er, fmt=mk, ls=ls, ms=MS[mk], color=INK, mfc=INK, mec=INK, mew=0.6, lw=0.9, zorder=3, **EB)
    up = r_[0] > 1
    axb.annotate("", xy=(1e-6, r_[0] * (2.6 if up else 1 / 2.6)), xytext=(1e-6, r_[0] * (1.45 if up else 1 / 1.45)),
                 arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", lw=0.7, color=INK, shrinkA=0, shrinkB=0), zorder=4)
    lbl = ("%.0f" % r_[0]) if r_[0] > 1 else ("%.2f" % r_[0])
    axb.text(1.45e-6, r_[0] * (1.1 if up else 0.9), "$" + lbl + "$", fontsize=ASs, ha="left", va="bottom" if up else "top")
axb.set_xscale("log"); axb.set_yscale("log"); axb.set_xlim(*XL); axb.set_ylim(0.025, 400)
pow10(axb, "x", [-6, -4, -2]); pow10(axb, "y", [-1, 0, 1, 2]); logminor(axb)
axb.set_xlabel(r"$\dot\gamma$", labelpad=0)
axb.set_ylabel(r"$\langle\sigma_{xy}\rangle_{\beta=0.5}/\langle\sigma_{xy}\rangle_{\beta=2}$", labelpad=1, fontsize=FSs - 1)

# ---------------- c: threshold bracket
axc.plot([0.45, 1.95], [FLOOR] * 2, color="0.55", lw=0.5, ls=(0, (3, 2)), zorder=1)
axc.text(1.93, FLOOR * 0.88, "floor", fontsize=ASs, color=MUTE, ha="right", va="top")
for key, lab, mk, ls, _, _ in CONV:
    for b, c, _ in MEM:
        d = FLOW[(key, b)]; f = fsub(key, b); y = d["s"][0]; ms = MS[mk]
        if d["flows"]:
            for xf in f: halo(axc, xf, y, ms)
        axc.plot(f, [y, y], color=c, lw=0.9, zorder=2)
        axc.errorbar(f, [y, y], yerr=[d["e"][0]] * 2, fmt=mk, ms=ms, color=c, mfc=mface(c, b), mec=c, mew=0.7, zorder=3, ls="", **EB)
fL = fsub("v0", 0.5); fS = fsub("v0", 2.0)
yL, yS = 4.2e-3, 1.9e-3
for (lo, hi, a) in ((1.0, fL[0], 0.60), (fL[0], fL[1], 0.20)):
    axc.fill_between([lo, hi], yL / 1.25, yL * 1.25, color=C_LA, alpha=a, lw=0)
for (lo, hi, a) in ((fS[1], 1.0, 0.60), (fS[0], fS[1], 0.20)):
    axc.fill_between([lo, hi], yS / 1.25, yS * 1.25, color=C_SA, alpha=a, lw=0)
axc.text(fL[1] + 0.03, yL, r"$f^*_L$", color=C_LA, fontsize=LSs, va="center", ha="left")
axc.text(fS[0], yS * 1.42, r"$f^*_S$", color=C_SA, fontsize=LSs, va="bottom", ha="left")
axc.plot([1.0, 1.0], [2.5e-6, 1.5e-2], color="0.55", lw=0.5, ls=":", zorder=0)
CHK["bracket"] = dict(fL_lower=1.0, fL_upper_subtypes=fL.round(3).tolist(), fS_upper=1.0, fS_lower_subtypes=fS.round(3).tolist(),
                      ratio_upper_small_subtypes=round(fL[0] / fS[0], 3), ratio_upper_large_subtypes=round(fL[1] / fS[1], 3))
axc.text(0.975, 0.50, r"$1<f^*_L/f^*_S\lesssim%.1f$" % (fL[0] / fS[0]), transform=axc.transAxes, ha="right", va="center", fontsize=ASs, color=INK)
axc.set_yscale("log"); axc.set_ylim(2.5e-6, 1.2e-2); axc.set_xlim(0.45, 1.95)
pow10(axc, "y", [-5, -4, -3]); logminor(axc, "y")
axc.set_xticks([0.6, 1.0, 1.4, 1.8]); axc.set_xticklabels([r"$0.6$", r"$1.0$", r"$1.4$", r"$1.8$"]); axc.xaxis.set_minor_locator(mpl.ticker.MultipleLocator(0.2))
axc.set_xlabel(r"$f_i/f_0$", labelpad=1); axc.set_ylabel(r"$\langle\sigma_{xy}\rangle(\dot\gamma=10^{-6})$", labelpad=1)

# ---------------- stored pre-shear configurations
TH = json.load(open(os.path.join(G.ROOT, "sheared_architecture", "theta_snapshots.json"))); CHK["snapshots"] = TH
MODEL = {k: m for k, _, _, _, m, _ in CONV}
def snap(key, b): return TH["%s_b%.1f" % (MODEL[key], b)]
# d
vals = {}
for j, (key, lab, mk, ls, _, _) in enumerate(CONV):
    for b, c, _ in MEM:
        v = snap(key, b)["drive_over_load_active"]; vals[(key, b)] = v; x = j + (-0.15 if b < 1 else 0.15); ms = MS[mk] * 1.15
        if fl(key, b): halo(axd, x, v, ms)
        axd.plot(x, v, mk, ms=ms, mfc=mface(c, b), mec=c, mew=0.8, zorder=3)
ys = max(v for k, v in vals.items() if not fl(*k)); yf = min(v for k, v in vals.items() if fl(*k))
CHK["d_max_above_floor"], CHK["d_min_flows"] = ys, yf
axd.axhspan(yf, ys, color=MUTE, alpha=0.15, lw=0, zorder=0)
axd.text(0.96, (ys + yf) / 2 + 0.002, "ranges overlap", fontsize=ASs, color=MUTE, ha="right", va="center", transform=axd.get_yaxis_transform())
axd.set_xticks([0, 1, 2]); axd.set_xticklabels(["equal\nforce", r"fixed $v_0$", r"fixed $\mathrm{Pe}_i$"], fontsize=ASs, linespacing=1.0)
axd.tick_params(axis="x", which="both", bottom=False, top=False, pad=3)
axd.set_xlim(-0.55, 2.55); axd.set_ylim(0, 0.14)
axd.set_yticks([0, 0.04, 0.08, 0.12]); axd.set_yticklabels([r"$0$", r"$0.04$", r"$0.08$", r"$0.12$"]); axd.yaxis.set_minor_locator(mpl.ticker.MultipleLocator(0.02))
axd.set_ylabel(r"$\langle f_i\rangle_a/\langle F^c_i\rangle_a$", labelpad=1)
# e
def theta(k, b, kap): s = snap(k, b); return s["Theta_R"] + kap * s["Theta_B"]
KEYS = [(k, b) for k, *_ in CONV for b, *_ in MEM]
def margin(kap):
    return min(theta(k, b, kap) for k, b in KEYS if fl(k, b)) - max(theta(k, b, kap) for k, b in KEYS if not fl(k, b))
KAP = 0.5
lo = max(theta(k, b, KAP) for k, b in KEYS if not fl(k, b)); hi = min(theta(k, b, KAP) for k, b in KEYS if fl(k, b))
xx = np.linspace(0, 0.045, 50)
axe.fill_between(xx, (lo - xx) / KAP, (hi - xx) / KAP, color=MUTE, alpha=0.15, lw=0, zorder=0)
for c0 in (lo, hi): axe.plot(xx, (c0 - xx) / KAP, color=MUTE, lw=0.6, ls=(0, (3, 2)), zorder=1)
for key, lab, mk, ls, _, _ in CONV:
    for b, c, _ in MEM:
        s = snap(key, b); ms = MS[mk] * 1.15
        if fl(key, b): halo(axe, s["Theta_R"], s["Theta_B"], ms)
        axe.plot(s["Theta_R"], s["Theta_B"], mk, ms=ms, mfc=mface(c, b), mec=("white" if b > 1 else c), mew=(0.5 if b > 1 else 0.8), zorder=3 + (0.1 if mk == "o" else 0))
axe.text(0.0405, 0.0395, r"$\kappa=0.5$", fontsize=ASs, color=MUTE, ha="right", va="top")
axe.text(0.0015, 0.0015, "above floor", fontsize=ASs, color=MUTE, ha="left", va="bottom")
axe.set_xlim(0, 0.042); axe.set_ylim(0, 0.042)
tk = [0, 0.01, 0.02, 0.03, 0.04]; tl = [r"$0$", r"$0.01$", r"$0.02$", r"$0.03$", r"$0.04$"]
axe.set_xticks(tk); axe.set_xticklabels(tl); axe.set_yticks(tk); axe.set_yticklabels(tl)
axe.set_xlabel(r"$\Theta_{\mathcal{R}}$", labelpad=1); axe.set_ylabel(r"$\Theta_{\mathcal{B}}$", labelpad=1)
CHK["e_kappa"], CHK["e_threshold_band"] = KAP, [lo, hi]
# f
kk = np.linspace(0, 2.0, 2001); mm = np.array([margin(k) for k in kk])
kc = kk[np.where(mm > 0)[0][-1]]; kmax = kk[mm.argmax()]
CHK["f_kappa_separating_max"] = float(kc); CHK["f_margin_at_0"] = float(margin(0.0)); CHK["f_margin_max"] = [float(kmax), float(mm.max())]
CHK["f_kappa_window"] = [float(kk[mm > 0].min()), float(kk[mm > 0].max())]
axf.axvspan(0.5, 1.0, color=MUTE, alpha=0.15, lw=0, zorder=0)
axf.text(0.75, -1.45, "Stokes\nbracket", fontsize=ASs, color=MUTE, ha="center", va="bottom", linespacing=1.0)
axf.plot([0, 2], [0, 0], color="0.55", lw=0.5, zorder=1)
axf.plot(kk[mm > 0], mm[mm > 0] * 100, color=INK, lw=1.1, zorder=3)
axf.plot(kk[mm <= 0], mm[mm <= 0] * 100, color=MUTE, lw=0.9, ls=(0, (3, 2)), zorder=3)
axf.plot([kmax], [mm.max() * 100], "o", ms=2.6, mfc=INK, mec=INK, zorder=4)
axf.annotate(r"$\kappa_c=%.2f$" % kc, (kc, 0), xytext=(1.58, 0.62), textcoords="data", fontsize=ASs, color=INK, ha="center", va="bottom",
             arrowprops=dict(arrowstyle="-", lw=0.5, color=MUTE, shrinkA=1, shrinkB=0))
axf.set_xlim(0, 2.0); axf.set_ylim(-1.7, 2.0)
axf.set_xticks([0, 0.5, 1, 1.5, 2]); axf.set_xticklabels([r"$0$", r"$0.5$", r"$1.0$", r"$1.5$", r"$2.0$"])
axf.set_yticks([-1, 0, 1, 2]); axf.set_yticklabels([r"$-1$", r"$0$", r"$1$", r"$2$"])
axf.set_xlabel(r"$\kappa$", labelpad=1); axf.set_ylabel(r"$\Delta\Theta\times10^{2}$", labelpad=1)
axf.text(1.97, 1.82, "one threshold\nseparates", fontsize=ASs, color=INK, ha="right", va="top", linespacing=1.0)
axf.text(1.97, -1.62, "no single\nthreshold", fontsize=ASs, color=MUTE, ha="right", va="bottom", linespacing=1.0)

# ---------------- key (top)
ky1, ky2 = FH - 3.2, FH - 8.0
xk = 14.5
ent = [(mk, ls, lab + r", $f_L/f_S=%s$" % fr) for _, lab, mk, ls, _, fr in CONV]
xs_ = [xk, xk + 52.0, xk + 105.0]
for (mk, ls, lab), x in zip(ent, xs_):
    ov.plot([x, x + 7.0], [ky1, ky1], color=INK, lw=0.9, ls=ls, solid_capstyle="butt")
    ov.plot([x + 3.5], [ky1], mk, ms=MS[mk], mfc=INK, mec=INK, mew=0.6)
    T(x + 9.0, ky1, lab, va="center", fontsize=ASs)
kx = xk
ov.plot([kx + 3.5], [ky2], "o", ms=4.6, mfc="white", mec=C_LA, mew=0.8); T(kx + 7.0, ky2, r"large active, $\beta=0.5$", va="center", fontsize=ASs, color=C_LA)
ov.plot([kx + 47.5], [ky2], "o", ms=4.6, mfc=C_SA, mec=C_SA, mew=0.8); T(kx + 51.0, ky2, r"small active, $\beta=2$", va="center", fontsize=ASs, color=C_SA)
ov.plot([kx + 91.5], [ky2], "o", ms=4.6 * 2.35, mfc=HALO, mec="none"); ov.plot([kx + 91.5], [ky2], "o", ms=4.6, mfc="white", mec=MUTE, mew=0.8)
T(kx + 96.5, ky2, r"halo: member flows at $\dot\gamma=10^{-6}$", va="center", fontsize=ASs)

fig.savefig("fig4_final.pdf"); fig.savefig("fig4_final.png", dpi=600); fig.savefig("fig4_final_preview.png", dpi=200)
json.dump(CHK, open("checks_fig4_final.json", "w"), indent=1, default=float)
print("kc", kc, "kmax", kmax, mm.max(), "band", lo, hi, "d", ys, yf)
for key in RAT: print(key, RAT[key][0][0], RAT[key][1][0])
