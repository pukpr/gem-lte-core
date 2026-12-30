"""Sealed r of the route with the pole tide on; 'beyond' = r between model and data after both lose trend + seasons + pole tide (fitted outside the block)."""
import json, sys, numpy as np; from pathlib import Path
def lin(t, v, h): x = (t-1950)/70; Z = np.c_[np.ones(len(t)), x, x*x, *[f(2*np.pi*k*t) for k in (1, 2, .843) for f in (np.sin, np.cos)]]; return Z @ np.linalg.lstsq(Z[~h], v[~h], rcond=None)[0]
def one(d, y):
    o = []
    for i in range(1, 5):
        a = np.loadtxt(d/f"lte_results.{i}.csv", delimiter=","); a = a[(a[:, 2] != 0) & (a[:, 0] <= 2025)]; t, m, v = a.T[:3]; h = (t >= y) & (t <= y+10); L = lin(t, v, h); c = lambda p, q: np.corrcoef(p, q)[0, 1]
        o.append((c(m[~h], v[~h]), c(m[h], v[h]), c(L[h], v[h]), c((m - lin(t, m, h))[h], (v - L)[h])))
    return np.mean(o, 0)
if __name__ == "__main__":
    S = "cwon"; Q = {(q["K"], q["y"]): q for q in (json.loads(l) for l in open("route_cw.log") if l.startswith("{"))}
    print("1960-70: shift | sheet | stage: train / sealed / pole-tide-only / beyond")
    for (K, y) in sorted(Q):
        if y == 1960: print(K, Q[K, y]["sheet"], *["%s %.3f/%+.3f/%+.3f/%+.3f" % (n, *one(Path(f"route/{S}_w{K}_{y}_{g}"), y)) for n, g in (("modest", "mod"), ("scan", "s"+Q[K, y]["sheet"]), ("polished", "pol"))])
    r0 = {}
    for K in (0, 41, 77):
        ys = [y for (k, y) in sorted(Q) if k == K]
        for n, g in (("modest", "mod"), ("scan", None), ("polished", "pol")):
            v = np.array([one(Path(f"route/{S}_w{K}_{y}_{g or 's'+Q[K, y]['sheet']}"), y) for y in ys]); e = lambda x: "%+.3f +- %.3f" % (x.mean(), x.std(ddof=1)/len(x)**.5); r0[K, n] = v
            print(f"shift {K:2d} {n:8s} n={len(ys)} train {v[:, 0].mean():.3f} | sealed {e(v[:, 1])} ({(v[:, 1] > 0).sum()}>0) | pole-tide only {e(v[:, 2])} | model - pole tide {e(v[:, 1]-v[:, 2])} | beyond {e(v[:, 3])}", v[:, 1].round(2) if K == 0 else "")
