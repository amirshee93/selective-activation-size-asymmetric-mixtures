"""Apply the companion (SheeYue2026contact, pull_1832) sigma_Y collapse to the selective-activation data.
Companion: x = phi - phiJ_ath(Lambda), phiJ_ath = 0.6359 + 0.070 Lambda, Lambda = delta + S_R delta^2;
sigma_Y = kT (phi-phiG)_+^aG / [(phiJ-phi)_+^dG + sG^dG] + cJ (phi-phiJ)_+^aJ  (Eq. 2, Table S3)
Low-shear crossover (Eq. S9, Table S2): log10 s = yf + (yg-yf+s z) H(z), H=0.5[1+tanh((z-zc)/w)], z = x - DphiG.
Data: processed mean/SEM flow curves on the box only (no raw VACC)."""
import glob,re,json,numpy as np,pandas as pd
from scipy.optimize import curve_fit, minimize
rng=np.random.default_rng(20261127)
R0=0.5; KT=1e-4
aG,dG,sG,aJ=1.01,1.24,0.0221,1.04   # Polydispersity v61 Table 1 (alpha_G for Pe<=5)
AON={10:0.69,15:0.64}               # alpha_on at merged onset Pe>=10
TS3={0:(0.035,-0.0584,0.0408),1:(0.032,-0.0475,0.0362),3:(0.025,-0.0122,0.0206),5:(0.029,0.0096,0.0175),10:(0.023,0.0347,0.0347),15:(0.023,0.0472,0.0472)}
TS2={0:(-6.21,-4.65,17,0.0013,0.019),5:(-5.88,-3.38,12,0.0013,0.013),10:(-5.85,-2.5,0.0,-0.004,0.015)}  # gdot=1e-6; s at Pe10 unresolved -> 0
ath=lambda L:0.6359+0.070*L
def unified(x,cJ,dG_,dJ_,Pe=0):
    x=np.asarray(x,float); g=np.clip(x-dG_,0,None); j=np.clip(dJ_-x,0,None); c=np.clip(x-dJ_,0,None)
    return KT*g**AON.get(Pe,aG)/(j**dG+sG**dG)+cJ*c**aJ
def master(x,Pe): return unified(x,*TS3[Pe],Pe)
def crossover(x,Pe):
    yf,yg,s,zc,w=TS2[Pe]; z=x-TS3[Pe][1]; H=0.5*(1+np.tanh((z-zc)/w)); return 10**(yf+(yg-yf+s*z)*H)
def hill(Pe,d0=-0.058,dm=0.115,Pc=3.94,m=1.61): return d0+dm*Pe**m/(Pe**m+Pc**m)
def hill_inv(d,d0=-0.058,dm=0.115,Pc=3.94,m=1.61):
    u=(d-d0)/dm
    return np.nan if (u<=0 or u>=1) else Pc*(u/(1-u))**(1/m)
def radii(a,b):
    RA=R0/(a+(1-a)*b**3)**(1/3); return np.array([RA,2**.5*RA,b*RA,2**.5*b*RA]),np.array([a/2,a/2,(1-a)/2,(1-a)/2])
def Lam(a,b):
    R,w=radii(a,b); m=(w*R).sum(); v=(w*(R-m)**2).sum(); d=np.sqrt(v)/m; S=(w*(R-m)**3).sum()/v**1.5; return d+S*d*d
hb=lambda g,y,k,n:y+k*g**n
def hbfit(g,s):
    try:
        p,c=curve_fit(hb,g,s,p0=[max(s[0]*0.8,1e-7),1,.5],bounds=([0,0,0],[np.inf,np.inf,1]),maxfev=20000)
        e=np.sqrt(c[0,0]); rr=np.sqrt(np.mean((hb(g,*p)-s)**2))/np.mean(s)
        return p[0],e,rr
    except Exception: return np.nan,np.nan,np.nan
def accept_comp(sy,e,rr): return bool(np.isfinite(sy) and rr<=0.05 and sy>=1e-6)          # companion rule
def accept_ours(sy,e,rr): return bool(np.isfinite(sy) and sy>0 and e/sy<0.25 and sy>5e-5)   # our paper rule
# ---------------- load states ----------------
import pathlib as _pl
_REPO = _pl.Path(__file__).resolve().parents[2]
FP = str(_REPO / 'data/Fixed_Pe/shear_stress'); FX = str(_REPO / 'data/Fixed_phi/shear_stress')
ST = str(_REPO / 'data/stokes')
rows=[]
def add(src,alloc,label,phi,a,b,g,s,se,conv='equal_force'):
    rows.append(dict(src=src,alloc=alloc,label=label,conv=conv,phi=phi,alpha=a,beta=b,g=g,s=s,se=se))
for alloc,sub in [('selective','active_passive'),('passive','passive'),('fully_active','active'),('random','random_activation')]:
    for p in sorted(glob.glob(f'{FP}/{sub}/data/shear_stress_phi_*.csv')):
        m=re.search(r'phi_([0-9.]+)_beta_([0-9.]+)\.csv',p); phi,b=float(m[1]),float(m[2]); d=pd.read_csv(p)
        g=d.iloc[:,0].values.astype(float); s=d.iloc[:,1].values.astype(float); se=d.iloc[:,2].values.astype(float) if d.shape[1]>2 else np.full_like(s,np.nan)
        lab=alloc if alloc!='selective' else ('large_active' if b<0.99 else ('small_active' if b>1.01 else 'beta~1'))
        add('alpha0.5_phiscan',alloc,lab,phi,0.5,b,g,s,se)
for p in sorted(glob.glob(f'{FX}/shear_stress_nr_*.csv')):
    m=re.search(r'nr_([0-9.]+)_beta_([0-9.]+)\.csv',p); a,b=float(m[1]),float(m[2]); d=pd.read_csv(p)
    g=d.iloc[:,0].values.astype(float); s=d.iloc[:,1].values.astype(float); se=d.iloc[:,2].values.astype(float)
    if a==0: alloc,lab='passive','passive'
    elif a==1: alloc,lab='fully_active','fully_active'
    else: alloc,lab='selective',('large_active' if b<0.99 else ('small_active' if b>1.01 else 'beta~1'))
    add('phi0.69_grid',alloc,lab,0.69,a,b,g,s,se)
for f,conv in [('alpha0.50_phi0.69_fixed_v0.csv','stokes_fixed_v0'),('alpha0.50_phi0.69_species_pe.csv','stokes_fixed_Pei')]:
    d=pd.read_csv(f'{ST}/{f}')
    for b,gg in d.groupby('beta'):
        add('stokes','selective','large_active' if b<1 else 'small_active',0.69,0.5,float(b),gg.shear_rate.values.astype(float),gg.sigma.values,gg['sem'].values,conv)
# fill missing SEM (passive / fully active have none) with median relative SEM of selective states at same rate
selrel={}
for r in rows:
    if r['alloc']=='selective' and np.all(np.isfinite(r['se'])):
        for gi,si,ei in zip(r['g'],r['s'],r['se']): selrel.setdefault(float('%.0e'%gi),[]).append(ei/si)
medrel={k:np.median(v) for k,v in selrel.items()}
for r in rows:
    r['se_imputed']=not np.all(np.isfinite(r['se']))
    if r['se_imputed']: r['se']=np.array([medrel[float('%.0e'%gi)]*si for gi,si in zip(r['g'],r['s'])])
NB=200
out=[]
for r in rows:
    g,s,se=r['g'],r['s'],r['se']; k=np.argsort(g); g,s,se=g[k],s[k],se[k]
    sy,e,rr=hbfit(g,s); L=Lam(r['alpha'],r['beta']); x=r['phi']-ath(L)
    bs=[]
    for _ in range(NB):
        sb=np.clip(s+rng.normal(0,se),1e-9,None); bs.append(hbfit(g,sb)[0])
    bs=np.array(bs)
    out.append(dict(src=r['src'],alloc=r['alloc'],label=r['label'],conv=r['conv'],phi=r['phi'],alpha=r['alpha'],beta=r['beta'],
        Lambda=L,x=x,sigmaY=sy,sigmaY_se=e,sigmaY_boot_sd=np.nanstd(bs),rel_rms=rr,yield_comp=accept_comp(sy,e,rr),yield_ours=accept_ours(sy,e,rr),
        sig_low=s[0],sig_low_se=se[0],se_imputed=r['se_imputed'],
        pred_Pe10=float(master(x,10)),pred_Pe0=float(master(x,0)),cross_Pe10=float(crossover(x,10)),cross_Pe0=float(crossover(x,0))))
D=pd.DataFrame(out); D.to_csv('states_all.csv',index=False)
print(D.groupby(['src','alloc','label']).agg(n=('x','size'),ny_comp=('yield_comp','sum'),ny_ours=('yield_ours','sum')).to_string())
