import sidata as D, numpy as np
from scipy.optimize import least_squares
PHIS = [round(p, 2) for p in np.arange(0.62, 0.725, 0.01)]
def states(resample=None, rng=None):
    out = []
    for phi in PHIS:
        for b in D.BS:
            g, s, se = D.protocol("active_passive", phi, b)
            if resample: s = s + rng.normal(0, 1, len(s)) * se
            r, sy, rel, _, _ = D.classify(g, s)
            if r and sy > D.FLOOR: out.append((phi, b, sy))
    return np.array(out)
def fit_shared(X):
    p, b, s = X.T; lo = b < 1
    def res(q):
        phi0, B, z, cl, ch = q
        x = p - phi0 - np.where(lo, cl, ch) * np.log(b) ** 2
        r = np.full(len(s), 4.0); g = x > 0
        r[g] = np.log(s[g]) - np.log(B) - z * np.log(x[g]); return r
    sol = least_squares(res, [0.667, 0.05, 1.0, 0.03, 0.06], bounds=([0.62, 1e-6, 0.3, 0, 0], [0.73, 5, 4, 1.5, 1.5]), max_nfev=20000)
    J = sol.jac; cov = np.linalg.pinv(J.T @ J) * np.sum(sol.fun ** 2) / max(len(s) - 5, 1)
    return sol.x, np.sqrt(np.diag(cov)), sol.fun
def fit_side(X, lo):
    p, b, s = X[X[:, 1] < 1].T if lo else X[X[:, 1] > 1].T
    def res(q):
        phi0, c, A, d = q; x = p - (phi0 + c * np.log(b) ** 2)
        r = np.full(len(s), 4.0); g = x > 0; r[g] = np.log(s[g]) - np.log(A) - d * np.log(x[g]); return r
    sol = least_squares(res, [0.685, 0.08, 0.05, 1.2], bounds=([0.62, 0.0, 1e-6, 0.3], [0.73, 1.5, 5, 4]), max_nfev=8000)
    return sol.x, len(s)
def phic(q, b):
    phi0, B, z, cl, ch = q
    return phi0 + np.where(b < 1, cl, ch) * np.log(b) ** 2 + (D.FLOOR / B) ** (1 / z)
if __name__ == "__main__":
    X = states(); print(len(X))
    q, e, r = fit_shared(X); print("shared", q, e)
    lo = X[:, 1] < 1; print("median |res|", np.median(np.abs(r[lo])), np.median(np.abs(r[~lo])))
    print("side lo", fit_side(X, True)); print("side hi", fit_side(X, False))
