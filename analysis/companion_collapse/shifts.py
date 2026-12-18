"""Per-member horizontal-shift test of the companion collapse: sigma_Y = A * F_Pe(x - s), F_Pe = companion Eq.2 with Table S3 params.
Uses the contiguous run of yielding states (companion acceptance) at alpha=0.5. Bootstrap: parametric (HB sd from SEM resampling)
plus resampling of the yielding states of each member, 300 resamples."""
import json,numpy as np,pandas as pd
from scipy.optimize import minimize_scalar,minimize
exec(open('analysis.py').read().split('# ---------------- load states')[0])
rng=np.random.default_rng(11)
D=pd.read_csv('states_all.csv'); sc=D[D.src=='alpha0.5_phiscan'].copy()
def contiguous(d):
    d=d.sort_values('phi'); y=d.yield_comp.values; k=len(y)
    while k>0 and y[k-1]: k-=1
    return d.iloc[k:], d.iloc[:k]
def loss_s(s,x,sy,w,Pe,A=1.0):
    p=A*master(x-s,Pe); 
    return np.sum(np.where(p>0,((np.log(sy)-np.log(np.maximum(p,1e-300)))*w)**2,(np.log(sy/1e-7)*w)**2+50))
def fit_shift(x,sy,w,Pe):
    grid=np.linspace(-0.08,0.08,801); L=[loss_s(s,x,sy,w,Pe) for s in grid]; s0=grid[int(np.argmin(L))]
    r=minimize_scalar(loss_s,bounds=(s0-2e-4,s0+2e-4),args=(x,sy,w,Pe),method='bounded'); return r.x,r.fun
def fit_shiftA(x,sy,w,Pe):
    best=None
    for s0 in np.linspace(-0.06,0.06,121):
        r=minimize(lambda q:loss_s(q[0],x,sy,w,Pe,np.exp(q[1])),[s0,0.0],method='Nelder-Mead')
        if best is None or r.fun<best.fun: best=r
    return best.x[0],np.exp(best.x[1]),best.fun
rows=[]
for lab,Pe in [('fully_active',10),('large_active',10),('small_active',10),('passive',0),('passive',10)]:
    for b,d in sc[sc.label==lab].groupby('beta'):
        y,f=contiguous(d)
        if len(y)<2: continue
        x=y.x.values; sy=y.sigmaY.values; rel=np.maximum(np.maximum(y.sigmaY_se,y.sigmaY_boot_sd)/sy,0.05); w=(1/rel).values
        s,_=fit_shift(x,sy,w,Pe); p=master(x-s,Pe); r=np.log10(sy/np.maximum(p,1e-300))
        sA,A,_=fit_shiftA(x,sy,w,Pe) if len(y)>=3 else (np.nan,np.nan,np.nan)
        B=[]
        for _ in range(300):
            i=rng.integers(0,len(y),len(y)); syb=np.clip(sy[i]+rng.normal(0,np.maximum(y.sigmaY_boot_sd.values[i],1e-12)),1e-7,None)
            B.append(fit_shift(x[i],syb,w[i],Pe)[0])
        B=np.array(B)
        # zero-parameter residual (s=0)
        p0=master(x,Pe); r0=np.log10(sy/np.maximum(p0,1e-300)); 
        rows.append(dict(alloc=lab,Pe_curve=Pe,beta=b,beta_conj=round(1/b,2),Lambda=y.Lambda.iloc[0],phiJ_ath=ath(y.Lambda.iloc[0]),
            n_yield=len(y),phi_onset=y.phi.min(),phi_last_fluid=f.phi.max() if len(f) else np.nan,
            Dphi_c_lo=(f.phi.max() if len(f) else np.nan)-ath(y.Lambda.iloc[0]),Dphi_c_hi=y.phi.min()-ath(y.Lambda.iloc[0]),
            shift=s,shift_sd=float(np.std(B)),shift_p16=float(np.percentile(B,16)),shift_p84=float(np.percentile(B,84)),
            DphiG_eff=TS3[Pe][1]+s,Pe_eff=hill_inv(TS3[Pe][1]+s) if Pe==10 else np.nan,
            rms_after_shift=float(np.sqrt(np.mean(r**2))),rms_zero_param=float(np.sqrt(np.mean(np.where(np.isfinite(r0)&(p0>0),r0,np.nan)**2))) if (p0>0).any() else np.nan,
            n_pred0_zero_param=int((p0<=0).sum()),shift_withA=sA,A=A))
S=pd.DataFrame(rows); S.to_csv('member_shifts.csv',index=False)
pd.set_option('display.width',250)
print(S[['alloc','Pe_curve','beta','Lambda','n_yield','phi_onset','Dphi_c_lo','Dphi_c_hi','shift','shift_sd','DphiG_eff','Pe_eff','rms_after_shift','rms_zero_param','n_pred0_zero_param','shift_withA','A']].round(4).to_string())
