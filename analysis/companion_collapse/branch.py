import json,numpy as np,pandas as pd
from scipy.optimize import minimize,minimize_scalar
exec(open('analysis.py').read().split('# ---------------- load states')[0])
exec(open('shifts.py').read().split('rows=[]')[0].split('rng=np.random.default_rng(11)')[1])
rng=np.random.default_rng(3)
S=pd.read_csv('member_shifts.csv')
# conjugate shift differences
out={}
pr=[]
for _,a in S[S.alloc=='large_active'].iterrows():
    b=S[(S.alloc=='small_active')&np.isclose(S.beta,round(1/a.beta,2),atol=0.011)]
    f=S[(S.alloc=='fully_active')&np.isclose(S.beta,a.beta)]
    if len(b): b=b.iloc[0]; pr.append(dict(beta_LA=a.beta,beta_SA=b.beta,Lambda=a.Lambda,s_LA=a['shift'],s_SA=b['shift'],s_FA=f['shift'].iloc[0],
        ds=b['shift']-a['shift'],ds_sd=float(np.hypot(a.shift_sd,b.shift_sd)),z=(b['shift']-a['shift'])/np.hypot(a.shift_sd,b.shift_sd),Pe_LA=a.Pe_eff,Pe_SA=b.Pe_eff))
P=pd.DataFrame(pr); P.to_csv('conjugate_shift_pairs.csv',index=False); print(P.round(4).to_string())
# branch-level: one shift per branch, and shift linear in Lambda
D=pd.read_csv('states_all.csv'); sc=D[D.src=='alpha0.5_phiscan']
def pooled(lab):
    Y=[]
    for b,d in sc[sc.label==lab].groupby('beta'):
        y,_=contiguous(d); Y.append(y)
    return pd.concat(Y)
for lab,Pe in [('large_active',10),('small_active',10),('fully_active',10),('passive',0)]:
    y=pooled(lab); x=y.x.values; sy=y.sigmaY.values; w=(1/np.maximum(np.maximum(y.sigmaY_se,y.sigmaY_boot_sd)/sy,0.05)).values; L=y.Lambda.values
    s1,c1=fit_shift(x,sy,w,Pe)
    def l2(q): return loss_s(0,x-(q[0]+q[1]*(L-0.3)),sy,w,Pe)
    best=min((minimize(l2,[s0,0],method='Nelder-Mead') for s0 in np.linspace(-0.03,0.02,26)),key=lambda r:r.fun)
    r1=np.log10(sy/np.maximum(master(x-s1,Pe),1e-300)); r2=np.log10(sy/np.maximum(master(x-(best.x[0]+best.x[1]*(L-0.3)),Pe),1e-300))
    # bootstrap slope
    B=[]
    for _ in range(100):
        i=rng.integers(0,len(y),len(y))
        def lb(q): return loss_s(0,x[i]-(q[0]+q[1]*(L[i]-0.3)),sy[i],w[i],Pe)
        B.append(minimize(lb,best.x,method='Nelder-Mead').x)
    B=np.array(B)
    out[lab]=dict(n=len(y),single_shift=s1,single_shift_med_abs=float(np.median(np.abs(r1))),single_shift_rms=float(np.sqrt(np.mean(np.clip(r1,-3,3)**2))),
        lin_s0_at_L0p3=best.x[0],lin_slope_dS_dLambda=best.x[1],lin_s0_sd=float(B[:,0].std()),lin_slope_sd=float(B[:,1].std()),
        lin_med_abs=float(np.median(np.abs(r2))),lin_rms=float(np.sqrt(np.mean(np.clip(r2,-3,3)**2))),
        AIC_single=c1+2,AIC_lin=best.fun+4)
    print(lab,{k:round(v,4) if isinstance(v,float) else v for k,v in out[lab].items()})
# required shift for single System-I points at phi=0.69 (Stokes and equal force)
def req_shift(x,sy,Pe=10):
    from scipy.optimize import brentq
    f=lambda s: np.log(max(master(x-s,Pe),1e-300))-np.log(sy)
    return brentq(f,-0.1,x-TS3[Pe][2]-1e-9)
Q=D[(D.phi==0.69)&(D.alpha==0.5)&(D.beta.isin([0.5,2.0]))&(D.src.isin(['alpha0.5_phiscan','stokes']))&(D.alloc=='selective')]
rs=[]
for _,q in Q.iterrows():
    yv=q.sigmaY if q.yield_comp else np.nan
    rs.append(dict(conv=q.conv,beta=q.beta,label=q.label,x=q.x,sigmaY=yv,yield_comp=q.yield_comp,yield_ours=q.yield_ours,sig_low=q.sig_low,
        required_shift=req_shift(q.x,yv) if q.yield_comp else np.nan,shift_bound=('s > %.4f (fluid at x)'%(q.x-TS3[10][2]-0.0)) if not q.yield_comp else ''))
R=pd.DataFrame(rs); print(R.to_string()); R.to_csv('systemI_conventions.csv',index=False)
json.dump(dict(branch=out,conj_pairs=P.to_dict('records')),open('branch_results.json','w'),indent=1,default=float)
