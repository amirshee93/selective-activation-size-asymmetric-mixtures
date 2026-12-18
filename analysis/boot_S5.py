"""200 bootstrap refits of the shared phi_G law (SI Sec. 9) for the S5b boundary band; each flow-curve stress resampled
within its s.e. over 5 realizations, sigma_Y refit (HB, 25% rule, > floor), shared law refit."""
import numpy as np, json, phig
rng = np.random.default_rng(20261120)
B = np.linspace(np.log(0.5), np.log(2.0), 121); bb = np.exp(B)
q0, e0, _ = phig.fit_shared(phig.states())
pc = []; Q = []
for i in range(200):
    X = phig.states(resample=True, rng=rng); q, _, _ = phig.fit_shared(X); Q.append(q); pc.append(phig.phic(q, bb))
pc = np.array(pc); Q = np.array(Q)
np.savez("boot_S5.npz", beta=bb, phic0=phig.phic(q0, bb), lo=np.percentile(pc, 16, 0), hi=np.percentile(pc, 84, 0), Q=Q, q0=q0)
json.dump(dict(q0=q0.tolist(), fit_se=e0.tolist(), boot_sd=Q.std(0).tolist()), open("boot_S5.json", "w"), indent=1)
print(q0, Q.std(0))
