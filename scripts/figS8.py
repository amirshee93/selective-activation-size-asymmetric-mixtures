"""Supplementary Fig. S8: force loading and backbone in the sheared configurations (gamma_dot=1e-6, phi=0.69).
Data: theta_arch.py on VACC (50 stored frames per run, all realizations); state table act_states_CD.csv; kappa scans."""
import json,os,numpy as np,pandas as pd,matplotlib as mpl
mpl.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import sys as _sys
_sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "common"))
import oldstyle as S
from oldstyle import FS,LS,AS,C_LA,C_SA,INK,MUTE,C_RAND
W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "sheared_architecture") + "/"
a=pd.read_csv(W+"act_states_CD.csv"); kd=pd.read_csv(W+"kappa_scan_D.csv"); kj=json.load(open(W+"analysis_D_kappa.json"))
C_ST="darkgreen"
def style(r):
    if r.set=="sel": return (C_LA if r.beta<1 else C_SA),"o"
    if r.set=="rnd": return C_RAND,"^"
    if r.set=="act": return INK,"s"
    if r.set=="stv0": return C_ST,"D"
    return C_ST,"v"
fig,axs=plt.subplots(1,3,figsize=(15,4.9)); fig.subplots_adjust(left=0.065,right=0.99,bottom=0.15,top=0.93,wspace=0.33)
# a: Theta_R vs Theta_B (local-stability backbone) for states with a backbone
ax=axs[0]; fin=np.isfinite(a.ThR_D_m)&np.isfinite(a.ThB_D_m)
for r in a[fin].itertuples():
    c,m=style(r); ax.plot(r.ThR_D_m,r.ThB_D_m,m,ms=5.5 if m!="o" else 5,mfc=c if r.glass else "white",mec=c,mew=0.9,zorder=3 if not r.glass else 2,alpha=0.9)
k=kj["boundary_k025"]; thr=k["thr"]; kap=0.25
xx=np.logspace(-4,np.log10(thr*0.999),200); ax.plot(xx,(thr-xx)/kap,"k--",lw=1.2)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(3e-4,5e-2); ax.set_ylim(3e-4,6e-2); S.logminor(ax)
ax.set_xlabel(r"$\Theta_{\mathcal{R}}$",labelpad=1); ax.set_ylabel(r"$\Theta_{\mathcal{B}}$",labelpad=1)
S.letter(ax,"a",dx=-0.2,dy=1.01)
# b: misclassified vs kappa
ax=axs[1]
tols=[("1.01",":"),("1.02","-"),("1.03","--")]
for t,ls in tols:
    f=W+(f"kappa_scan_D_tol{t}.csv" if t!="1.02" else "kappa_scan_D.csv")
    if not os.path.exists(f): continue
    d=pd.read_csv(f); ax.plot(d.kappa,100*(1-d.n_correct_finite/d.n_finite),color=INK,ls=ls,lw=1.6 if t=="1.02" else 1.2,label=rf"${t}\,(R_i+R_j)$, ${int(d.n_finite.iloc[0])}$ states")
b=kj["finite"]; ax.axvspan(b["p16"],b["p84"],color="0.85",zorder=0)
ax.set_xlim(0,3); ax.set_ylim(0,None); ax.set_xlabel(r"$\kappa$",labelpad=1); ax.set_ylabel(r"misclassified states (%)",labelpad=2)
ax.legend(loc="lower right",fontsize=LS-3,title="contacts within",title_fontsize=LS-3)
S.letter(ax,"b",dx=-0.17,dy=1.01)
# c: backbone fraction vs low-shear stress
ax=axs[2]
for r in a.itertuples():
    c,m=style(r); ax.plot(max(abs(r.slow),1e-6),r.nbb_D,m,ms=5.5 if m!="o" else 5,mfc=c if r.glass else "white",mec=c,mew=0.9,alpha=0.9)
ax.axvline(5e-5,color=MUTE,ls="--",lw=1)
ax.set_xscale("log"); ax.set_xlim(1e-6,2e-3); S.logminor(ax,"x"); ax.set_ylim(-0.03,1.0)
ax.set_xlabel(r"$|\sigma_{xy}|(\dot\gamma=10^{-6})$",labelpad=1); ax.set_ylabel(r"backbone fraction $N_{\mathcal{B}}/N$",labelpad=2)
S.letter(ax,"c",dx=-0.2,dy=1.01)
H=[Line2D([],[],ls="",marker="o",mfc=C_LA,mec=C_LA,label=r"selective, $\beta<1$"),Line2D([],[],ls="",marker="o",mfc=C_SA,mec=C_SA,label=r"selective, $\beta>1$"),
   Line2D([],[],ls="",marker="^",mfc=C_RAND,mec=C_RAND,label="random"),Line2D([],[],ls="",marker="s",mfc=INK,mec=INK,label="fully active"),
   Line2D([],[],ls="",marker="D",mfc=C_ST,mec=C_ST,label=r"Stokes, fixed $v_0$"),Line2D([],[],ls="",marker="v",mfc=C_ST,mec=C_ST,label=r"Stokes, fixed $\mathrm{Pe}_i$"),
   Line2D([],[],ls="",marker="o",mfc="white",mec=MUTE,label="flowing")]
axs[2].legend(handles=H,loc="upper left",fontsize=LS-4,ncol=1)
fig.savefig("figS8.png",dpi=600); fig.savefig("figS8.pdf")
