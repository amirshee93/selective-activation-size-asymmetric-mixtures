"""Supplementary Fig. S3: size-resolved coordination, bond order and contact load of conjugate members (alpha=0.5).
Data: SUP/fnr/pair_metrics/summary.csv (Z_large, Z_small, load_large, load_small per realization; 20 configurations in
the latter half of each gdot=1e-6 trajectory; realizations idx 0,1,2) and SUP/fnr/q6_current/q6_summary.csv (Q6)."""
import json, numpy as np, pandas as pd, matplotlib as mpl
mpl.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "common"))
import sidata as D; from sidata import S
from oldstyle import FS, LS, AS, C_LA, C_SA, INK, MUTE
pm = pd.read_csv(f"{D.SUP}/fnr/pair_metrics/summary.csv"); q6 = pd.read_csv(f"{D.SUP}/fnr/q6_current/q6_summary.csv")
def agg(df, col, phi):
    d = df[np.isclose(df.phi, phi)].groupby("beta")[col]
    m, s, n = d.mean(), d.std(ddof=1), d.count()
    return m, s / np.sqrt(n), n
CL, CS = "#c0392b", "#2471a3"   # particle class colours (large, small) as in the previous S3
fig, axs = plt.subplots(2, 3, figsize=(12, 7.2)); fig.subplots_adjust(left=0.075, right=0.985, bottom=0.085, top=0.955, wspace=0.38, hspace=0.24)
chk = {"n_real": {}}
for row, phi in enumerate((0.68, 0.69)):
    for col, (df, key, ylab) in enumerate(((pm, "Z", r"$Z$"), (q6, "Q6", r"$Q_6$"), (pm, "load", r"$\langle F^c_i\rangle$"))):
        ax = axs[row, col]
        for cls, c, mk in (("large", CL, "o"), ("small", CS, "s")):
            m, e, n = agg(df, f"{key}_{cls}", phi)
            chk["n_real"][f"{key}_{cls}_{phi}"] = {str(k): int(v) for k, v in n.items() if v != 3}
            for lo in (True, False):
                bs = [b for b in m.index if (b < 1) == lo]; x = np.array([max(b, 1 / b) for b in bs]); o = np.argsort(x)
                ax.errorbar(x[o], m[bs].values[o], e[bs].values[o], color=c, ls="--" if lo else "-", lw=1.2, marker=mk, ms=6,
                            mfc="white" if lo else c, mec=c if lo else "k", mew=0.9, capsize=1.8, elinewidth=0.8, zorder=3 if lo else 2)
        ax.set_xscale("log"); ax.set_xlim(1.0, 2.08); ax.set_xticks([1.0, 1.2, 1.5, 2.0]); ax.set_xticklabels([r"$1.0$", r"$1.2$", r"$1.5$", r"$2.0$"]); ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        if row == 1: ax.set_xlabel(r"$\max(\beta,1/\beta)$", labelpad=0)
        ax.set_ylabel(ylab, labelpad=3)
        S.letter(ax, "abcdef"[3 * row + col], dx=-0.24, dy=1.01)
    axs[row, 0].text(0.96, 0.95, rf"$\phi={phi:.2f}$", transform=axs[row, 0].transAxes, ha="right", va="top", fontsize=AS + 2)
for col, lim in enumerate(((0.8, 7.2), (0.24, 0.35), (0.008, 0.14))):
    for row in range(2): axs[row, col].set_ylim(*lim)
H = [Line2D([], [], color=CL, ls="--", marker="o", mfc="white", mec=CL, ms=6, label=r"large, $\beta<1$"), Line2D([], [], color=CL, ls="-", marker="o", mfc=CL, mec="k", ms=6, label=r"large, $\beta>1$"),
     Line2D([], [], color=CS, ls="--", marker="s", mfc="white", mec=CS, ms=6, label=r"small, $\beta<1$"), Line2D([], [], color=CS, ls="-", marker="s", mfc=CS, mec="k", ms=6, label=r"small, $\beta>1$")]
axs[0, 2].legend(handles=H, loc="upper right", fontsize=LS - 3)
fig.savefig("figS3.png", dpi=600); fig.savefig("figS3.pdf")
# checks: numbers quoted in SI/main
def v(df, k, phi, b): m, e, n = agg(df, k, phi); return float(m[b]), float(e[b]), int(n[b])
chk["idx"] = sorted(map(int, pm.idx.unique())); chk["load_active_069"] = {b: v(pm, "load_active", 0.69, b) for b in (0.5, 2.0)}
chk["Z069"] = {b: (v(pm, "Z_large", 0.69, b)[0], v(pm, "Z_small", 0.69, b)[0]) for b in (0.5, 2.0, 0.96, 1.04)}
chk["Z068"] = {b: (v(pm, "Z_large", 0.68, b)[0], v(pm, "Z_small", 0.68, b)[0]) for b in (0.5, 2.0, 0.96, 1.04)}
def maxrel_sem(df, key):
    out = []
    for phi in (0.68, 0.69):
        for cls in ("large", "small"):
            m, e, n = agg(df, f"{key}_{cls}", phi); out.append(float((e / m).max()))
    return max(out)
chk["max_rel_sem"] = {k: maxrel_sem(df, k) for df, k in ((pm, "Z"), (q6, "Q6"), (pm, "load"))}
# conjugate agreement for max<=1.3 and at 2
pairs = list(zip(D.BS[:10], D.BS[10:][::-1]))
def conj(df, key, sel):
    r = []
    for phi in (0.68, 0.69):
        for cls in ("large", "small"):
            m = agg(df, f"{key}_{cls}", phi)[0]
            for bl, bh in pairs:
                if sel(max(bh, 1 / bl)): r.append(abs(m[bl] / m[bh] - 1))
    return float(max(r))
chk["conj_le13"] = {k: conj(df, k, lambda x: x <= 1.3 + 1e-9) for df, k in ((pm, "Z"), (q6, "Q6"), (pm, "load"))}
chk["conj_all_Q6"] = conj(q6, "Q6", lambda x: True)
chk["at2_LA_lower"] = {f"{k}_{cls}_{phi}": float(1 - agg(df, f"{k}_{cls}", phi)[0][0.5] / agg(df, f"{k}_{cls}", phi)[0][2.0]) for df, k in ((pm, "Z"), (pm, "load")) for cls in ("large", "small") for phi in (0.68, 0.69)}
json.dump(chk, open("figS3_checks.json", "w"), indent=1); print(json.dumps(chk, indent=0))
