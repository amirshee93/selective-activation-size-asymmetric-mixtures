"""Drive/load analysis of the six stored pre-shear configurations (one per convention per member).
Contacts r<Ri+Rj, Morse force (kappa=0.01, D0 normalised as in the run script), backbone = iterative removal z<4."""
import sys, json, numpy as np
from scipy.spatial import cKDTree
import pathlib as _pl
SNAP = str(_pl.Path(__file__).resolve().parents[1] / "data/stokes/snapshots") + "/"
KAPPA = 0.01; F0 = 3e-3   # f0 = v0/mu, v0 = Pe*3kT/a0 = 3e-3 (gen_r4.SNAP_VREF), mu = 1
def radii(alpha, beta, R0=0.5):
    RA = R0 / (alpha + (1 - alpha) * beta ** 3) ** (1 / 3); RC = beta * RA
    return np.array([RA, RA * 2 ** .5, RC, RC * 2 ** .5])
def morse_force(r, r0):
    U0 = 1.0 / (np.exp(2 * KAPPA * r0) - 2 * np.exp(KAPPA * r0) + 1); x = r - r0
    return 2 * U0 * KAPPA * (np.exp(-2 * KAPPA * x) - np.exp(-KAPPA * x))
def fprop(model, R):
    if model == "reference": return np.ones_like(R)
    if model == "fixed_v0": return R / 0.5
    return 0.5 / R
def backbone(pr, N):
    alive = np.ones(N, bool)
    while True:
        m = alive[pr[:, 0]] & alive[pr[:, 1]]
        z = np.bincount(pr[m].ravel(), minlength=N); rm = alive & (z < 4)
        if not rm.any(): return alive
        alive[rm] = False
out = {}
for model in ("reference", "fixed_v0", "fixed_pe"):
    for beta in (0.5, 2.0):
        d = np.load(SNAP + f"{model}_beta{beta}_idx0_equilibrium.npz")
        L = float(d["box"][0]); assert np.allclose(d["box"][:3], L) and np.allclose(d["box"][3:], 0)
        p = d["position"].astype(float); t = d["typeid"]; R = radii(0.5, beta)[t]; N = len(R)
        tr = cKDTree((p + L / 2) % L, boxsize=L); pr = tr.query_pairs(2 * R.max(), output_type="ndarray")
        dv = p[pr[:, 1]] - p[pr[:, 0]]; dv -= L * np.round(dv / L); r = np.linalg.norm(dv, axis=1)
        r0 = R[pr[:, 0]] + R[pr[:, 1]]; k = r < r0; pr, f = pr[k], morse_force(r[k], r0[k])
        Fc = np.bincount(pr[:, 0], f, N) + np.bincount(pr[:, 1], f, N)
        Z = np.bincount(pr.ravel(), minlength=N)
        bb = backbone(pr, N); act = t < 2; large = (t < 2) if beta < 1 else (t >= 2)
        fi = np.where(act, fprop(model, R), 0.0) * F0
        loadB = Fc[bb].sum()
        res = dict(N=N, L=L, phi=float((4/3*np.pi*R**3).sum()/L**3), n_contacts=int(len(pr)),
                   f_sub=[round(float(x),3) for x in fprop(model, radii(0.5,beta)[:2])],
                   bb_frac_all=float(bb.mean()), bb_frac_active=float(bb[act].mean()), bb_frac_large=float(bb[large].mean()),
                   bb_frac_small=float(bb[~large].mean()),
                   Fc_per_active=float(Fc[act].mean()), Fc_per_active_bb=float(Fc[act & bb].mean()),
                   Fc_per_large=float(Fc[large].mean()), Fc_per_small=float(Fc[~large].mean()),
                   Z_active=float(Z[act].mean()),
                   drive_over_load_active=float(fi[act].mean() / Fc[act].mean()),
                   Theta_R=float(fi[act & ~bb].sum() / loadB), Theta_B=float(fi[act & bb].sum() / loadB),
                   src=f"{model}_beta{beta}_idx0_equilibrium.npz", job=str(d["job"]), step=int(d["step"]))
        out[f"{model}_b{beta}"] = res
        print(model, beta, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if k not in ("src","job")})
json.dump(out, open("theta_snapshots.json", "w"), indent=1)
